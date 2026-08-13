# Ceramics Competition Rules Assistant

<!--
PLACEHOLDER — write this in your own words. A sentence or two on:
- What made you want to build this
- What problem it solves for you personally
- Any context about how you use it (e.g. tracking application deadlines,
  comparing prize money, checking eligibility rules across competitions)
-->
*[Your story goes here — why you built this, and what problem it solves for you.]*

## What This App Does

This is a small command-line tool you run on your own computer. You type a plain-English
question about any of the ceramics competitions in your `documents/` folder — deadlines, fees,
eligibility rules, prize amounts, shipping instructions, anything in the PDFs — and it gives you
a written answer, along with the exact filename and quoted passage the answer is based on.

No answer is ever given without a citation you can check for yourself against the source PDF.

## How It Works, in Plain English

This app uses a technique called **RAG** (Retrieval-Augmented Generation). Instead of asking an
AI to answer from memory (where it might guess or make things up), it first looks up the actual
relevant text in your documents, and only then asks the AI to write an answer *using that text*.

Here's the flow, step by step:

1. **Reading your PDFs.** Every PDF in the `documents/` folder gets read and broken into smaller
   pieces of text.
2. **"Fingerprinting" each piece.** Each piece of text is converted into a list of numbers (called
   an *embedding*) that captures its meaning — so pieces about similar topics end up with similar
   numbers, even if they use different words. This happens entirely on your own computer, for
   free, using an open-source model — nothing is sent anywhere for this step.
3. **Storing them locally.** All those "fingerprints" are saved in a small local database (called
   Chroma) that lives in the `chroma_db` folder on your machine. Your documents never leave your
   computer.
4. **Asking a question.** When you type a question, it gets fingerprinted the same way, and the
   app finds the pieces of text in your documents whose fingerprints are the closest match.
5. **Writing the answer.** Only now does the app contact an AI (Claude, made by Anthropic) —
   sending it your question plus the matching passages, and asking it to write an answer using
   *only* that text, and to quote exactly what it relied on. This is the one step that uses the
   internet, and the only step that costs a small amount of money per question.

Because the AI is told to answer only from the retrieved passages (and to say so if the answer
isn't in there), it's much less likely to invent facts than if you'd just asked it the question
directly.

## Project Structure

| File / folder | What it is |
|---|---|
| `ask.py` | The main app — run this to ask questions |
| `eval.py` | A testing script that automatically grades the app's answers against a set of known questions/answers |
| `eval_questions.csv` | The 20 test questions and the answers you'd accept, used by `eval.py` |
| `eval_results_*.csv` | Saved scoring results from past evaluation runs (see RESULTS below) |
| `documents/` | Put your competition-rules PDFs here (kept local only, never uploaded) |
| `chroma_db/`, `docstore/` | The local search index, automatically generated from `documents/` — safe to delete, it will just rebuild next run |
| `.env` | Holds your private Anthropic API key (never shared or uploaded) |
| `requirements.txt` | The list of Python packages this app needs |

## How to Run It

**1. Install Python** (version 3.10 or newer) if you don't already have it, from
[python.org](https://www.python.org/downloads/).

**2. Open a terminal in this project folder.**

**3. Create a virtual environment** (a self-contained space for this project's packages, so it
doesn't interfere with anything else on your computer):
```bash
python -m venv venv
```

> **Windows note:** if your project folder path is very long (deeply nested folders with long
> names), you may hit a Windows 260-character path limit while installing packages. If that
> happens, create the virtual environment somewhere shorter instead, e.g. `python -m venv
> C:\rag-venv`, and use that path in the steps below.

**4. Activate it and install the required packages:**
```bash
venv\Scripts\activate
pip install -r requirements.txt
```

**5. Add your Anthropic API key.** Create a file named `.env` in this folder containing:
```
ANTHROPIC_API_KEY=your-key-here
```
Get a key from [console.anthropic.com](https://console.anthropic.com/) if you don't have one.
**Never share this file or commit it to GitHub** — it's already excluded via `.gitignore`.

**6. Add your PDFs** to the `documents/` folder.

**7. Run the app:**
```bash
python ask.py
```
The first run will read all your PDFs and build the local search index (this can take a few
minutes and is free). After that, just type your question and press Enter. Type `quit` to exit.

**Cost:** browsing, searching, and building the index are all free and local. Each question you
ask makes one small paid call to the Anthropic API — typically a fraction of a cent.

## Testing the App's Accuracy

`eval.py` runs a fixed set of 20 test questions (in `eval_questions.csv`) through the app and
uses Claude as an automatic "judge" to score each answer on four things:

- **Context relevance** — did it find the right passages?
- **Groundedness** — is every claim in the answer actually backed by what it found (no
  made-up information)?
- **Answer relevance** — does the answer actually address the question asked?
- **Correctness** — does it match the answer a human said they'd accept?

Run it with:
```bash
python eval.py
```
Results are saved to a CSV file you can open in Excel or Google Sheets.

## RESULTS

<!--
PLACEHOLDER — paste your evaluation results table here, e.g. comparing the different
retrieval strategies tested (naive / sentence-window / auto-merging), and their average
scores across the four metrics above.
-->
*[Paste your eval results table here.]*

<!--
PLACEHOLDER — write a paragraph in your own words about what you learned: which retrieval
approach worked best and why you think that is, what tradeoffs you noticed (e.g. speed vs.
accuracy, precision vs. context), and anything surprising from the results.
-->
*[Paste your tradeoff paragraph here.]*
