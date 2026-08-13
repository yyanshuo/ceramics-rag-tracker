import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Reuses the exact same retrieval/LLM/embedding setup as ask.py, so the
# evaluation runs against the real app, not a separate copy of it.
from ask import build_query_engine, Settings

BASE_DIR = Path(__file__).parent
QUESTIONS_CSV = BASE_DIR / "eval_questions.csv"
RESULTS_CSV = BASE_DIR / "eval_results.csv"

METRICS = ["context_relevance", "groundedness", "answer_relevance", "correctness"]

JUDGE_PROMPT = """You are an expert evaluator grading a Retrieval-Augmented Generation (RAG) \
system that answers questions about ceramics competition rules.

QUESTION:
{question}

RETRIEVED PASSAGES (what the system found in the source documents and used to answer):
{retrieved_passages}

GENERATED ANSWER (what the system said):
{generated_answer}

REFERENCE ANSWER (a human-verified correct answer):
{expected_answer}

Score the system on these four dimensions, each from 1 (very poor) to 5 (excellent):

1. context_relevance: Do the RETRIEVED PASSAGES actually contain information relevant to \
answering the QUESTION? (Judge the retrieval step itself, separate from what the answer says.)
2. groundedness: Is every factual claim in the GENERATED ANSWER actually supported by the \
RETRIEVED PASSAGES? Penalize any claim not backed by the passages, even if it happens to be true.
3. answer_relevance: Does the GENERATED ANSWER actually address what was asked, on-topic and \
complete?
4. correctness: Does the GENERATED ANSWER match the REFERENCE ANSWER in substance (same facts \
and conclusion), even if worded differently?

Respond with ONLY a JSON object and nothing else, in exactly this format:
{{
  "context_relevance": {{"score": <1-5>, "reason": "<one short sentence>"}},
  "groundedness": {{"score": <1-5>, "reason": "<one short sentence>"}},
  "answer_relevance": {{"score": <1-5>, "reason": "<one short sentence>"}},
  "correctness": {{"score": <1-5>, "reason": "<one short sentence>"}}
}}
"""


def load_questions():
    with open(QUESTIONS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_judge_json(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def evaluate_one(query_engine, row: dict) -> dict:
    question = row["question"]
    expected_answer = row["expected_answer"]

    response = query_engine.query(question)
    generated_answer = str(response).strip()

    retrieved_files = []
    passage_blocks = []
    for node in response.source_nodes:
        filename = node.node.metadata.get("file_name", "unknown file")
        retrieved_files.append(filename)
        passage_blocks.append(f"[{filename}]: {node.node.get_content().strip()}")
    retrieved_passages = "\n\n".join(passage_blocks) if passage_blocks else "(nothing retrieved)"

    judge_prompt = JUDGE_PROMPT.format(
        question=question,
        retrieved_passages=retrieved_passages,
        generated_answer=generated_answer,
        expected_answer=expected_answer,
    )
    judge_raw = Settings.llm.complete(judge_prompt).text
    scores = parse_judge_json(judge_raw)

    result = {
        "id": row["id"],
        "question": question,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "expected_source_file": row["source_file"],
        "retrieved_files": "; ".join(dict.fromkeys(retrieved_files)),
    }
    for metric in METRICS:
        result[f"{metric}_score"] = scores[metric]["score"]
        result[f"{metric}_reason"] = scores[metric]["reason"]
    return result


def main():
    questions = load_questions()
    print(f"Loaded {len(questions)} questions from {QUESTIONS_CSV.name}")

    query_engine = build_query_engine()

    fieldnames = (
        ["id", "question", "expected_answer", "generated_answer",
         "expected_source_file", "retrieved_files"]
        + [f"{m}_score" for m in METRICS]
        + [f"{m}_reason" for m in METRICS]
    )

    results = []
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in questions:
            print(f"[{row['id']}/{len(questions)}] {row['question']}")
            try:
                result = evaluate_one(query_engine, row)
            except Exception as e:
                print(f"  ERROR: {e}")
                result = {k: "" for k in fieldnames}
                result.update(id=row["id"], question=row["question"],
                               expected_answer=row["expected_answer"])
                result["generated_answer"] = f"ERROR: {e}"
            writer.writerow(result)
            f.flush()
            results.append(result)

    print(f"\nSaved detailed results to {RESULTS_CSV.name}\n")

    print("--- Average scores across all questions ---")
    for metric in METRICS:
        scores = [r[f"{metric}_score"] for r in results if isinstance(r.get(f"{metric}_score"), int)]
        if scores:
            avg = sum(scores) / len(scores)
            print(f"{metric}: {avg:.2f} / 5  (n={len(scores)})")
        else:
            print(f"{metric}: no valid scores")


if __name__ == "__main__":
    main()
