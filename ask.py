import os
import sys
from pathlib import Path

# Windows terminals default to a limited encoding (cp1252) that can't display
# every character PDFs may contain; switch stdout to UTF-8 and substitute
# anything it still can't render instead of crashing.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv()

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
    PromptTemplate,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ceramics_docs"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

if not ANTHROPIC_API_KEY:
    print("ERROR: ANTHROPIC_API_KEY not found. Check that your .env file exists and has it set.")
    sys.exit(1)

# Local, free embedding model - runs on your machine, no API calls, no cost.
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
# Anthropic is only used for generating the final answer text.
Settings.llm = Anthropic(model=ANTHROPIC_MODEL, api_key=ANTHROPIC_API_KEY)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

QA_TEMPLATE = PromptTemplate(
    "You are a helpful assistant answering questions about ceramics competition rules "
    "using ONLY the context passages below. Each passage is labeled with its source file.\n\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Instructions:\n"
    "1. Answer the question using only the information in the context above.\n"
    "2. You MUST quote the exact sentence(s) you relied on, and name the source file it "
    "came from, in this format: According to \"<filename>\": \"<exact quoted passage>\"\n"
    "3. If the context does not contain the answer, say so clearly instead of guessing.\n\n"
    "Question: {query_str}\n"
    "Answer:"
)


def build_or_load_index() -> VectorStoreIndex:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    if collection.count() > 0:
        print(f"Found an existing index with {collection.count()} chunks. Loading it...")
        return VectorStoreIndex.from_vector_store(vector_store)

    print("No existing index found. Reading PDFs from documents/ and building one now...")
    if not DOCS_DIR.exists() or not any(DOCS_DIR.glob("*.pdf")):
        print(f"ERROR: No PDF files found in {DOCS_DIR}")
        sys.exit(1)

    documents = SimpleDirectoryReader(str(DOCS_DIR)).load_data()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    print(f"Indexed {len(documents)} document(s) into {collection.count()} chunks.")
    return index


def main():
    index = build_or_load_index()
    query_engine = index.as_query_engine(
        similarity_top_k=4,
        text_qa_template=QA_TEMPLATE,
    )

    print("\nCeramics Rules Q&A. Ask a question, or type 'quit' to exit.\n")
    while True:
        question = input("Your question: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        response = query_engine.query(question)

        print("\n--- Answer ---")
        print(str(response).strip())

        print("\n--- Sources retrieved ---")
        for node in response.source_nodes:
            filename = node.node.metadata.get("file_name", "unknown file")
            snippet = node.node.get_content().strip().replace("\n", " ")
            if len(snippet) > 300:
                snippet = snippet[:300] + "..."
            print(f'[{filename}] (relevance {node.score:.2f}): "{snippet}"')
        print()


if __name__ == "__main__":
    main()
