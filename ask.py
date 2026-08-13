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
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
DOCSTORE_DIR = BASE_DIR / "docstore"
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

# Auto-merging retrieval: each document is split into a hierarchy of chunk
# sizes (small chunks nested inside bigger "parent" chunks, nested inside
# even bigger ones). Search matches on the small chunks, but if enough
# small chunks from the same parent get retrieved together, they're
# replaced by their larger parent section before being sent to the model.
NODE_PARSER = HierarchicalNodeParser.from_defaults()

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


def build_index_and_storage_context() -> tuple[VectorStoreIndex, StorageContext]:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    if collection.count() > 0 and (DOCSTORE_DIR / "docstore.json").exists():
        print(f"Found an existing index with {collection.count()} leaf chunks. Loading it...")
        docstore = SimpleDocumentStore.from_persist_dir(str(DOCSTORE_DIR))
        storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(vector_store)
        return index, storage_context

    print("No existing index found. Reading PDFs from documents/ and building one now...")
    if not DOCS_DIR.exists() or not any(DOCS_DIR.glob("*.pdf")):
        print(f"ERROR: No PDF files found in {DOCS_DIR}")
        sys.exit(1)

    documents = SimpleDirectoryReader(str(DOCS_DIR)).load_data()
    all_nodes = NODE_PARSER.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(all_nodes)

    # The docstore holds every node in the hierarchy (leaves AND their
    # parents), so the retriever has something to merge small chunks into.
    # Only the leaf nodes get embedded/searched in Chroma.
    docstore = SimpleDocumentStore()
    docstore.add_documents(all_nodes)
    storage_context = StorageContext.from_defaults(docstore=docstore, vector_store=vector_store)

    index = VectorStoreIndex(leaf_nodes, storage_context=storage_context, show_progress=True)
    DOCSTORE_DIR.mkdir(exist_ok=True)
    storage_context.persist(persist_dir=str(DOCSTORE_DIR))

    print(
        f"Indexed {len(documents)} document(s) into {len(leaf_nodes)} leaf chunks "
        f"({len(all_nodes)} total nodes across the hierarchy)."
    )
    return index, storage_context


def build_query_engine() -> RetrieverQueryEngine:
    index, storage_context = build_index_and_storage_context()
    base_retriever = index.as_retriever(similarity_top_k=4)
    retriever = AutoMergingRetriever(base_retriever, storage_context, verbose=True)
    return RetrieverQueryEngine.from_args(retriever, text_qa_template=QA_TEMPLATE)


def main():
    query_engine = build_query_engine()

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
