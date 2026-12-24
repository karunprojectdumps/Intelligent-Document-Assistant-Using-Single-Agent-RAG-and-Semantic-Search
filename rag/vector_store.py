
from pathlib import Path
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag.document_loader import load_documents, split_documents


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# FAISS database directory
VECTOR_DB_PATH = BASE_DIR / "vector_db"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Load embedding model
@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# Create FAISS vector database
def create_vector_store():

    print("Loading PDF documents...")

    documents = load_documents()

    if not documents:
        raise ValueError("No PDF documents found.")

    print("Splitting documents...")

    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks available.")

    print("Loading embedding model...")

    embeddings = get_embeddings()

    print("Creating FAISS vector database...")

    db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTOR_DB_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    db.save_local(str(VECTOR_DB_PATH))

    print("Vector database created successfully!")

    return db


# Load existing FAISS database
def load_vector_store():

    index_file = VECTOR_DB_PATH / "index.faiss"
    metadata_file = VECTOR_DB_PATH / "index.pkl"

    if not index_file.exists() or not metadata_file.exists():

        print("Vector database not found. Creating database...")

        return create_vector_store()

    print("Loading existing vector database...")

    db = FAISS.load_local(
        str(VECTOR_DB_PATH),
        get_embeddings(),
        allow_dangerous_deserialization=True
    )

    return db


# Perform semantic search
def semantic_search(query, k=4):

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    db = load_vector_store()

    results = db.similarity_search(
        query=query,
        k=k
    )

    return results


# Semantic search with similarity scores
def semantic_search_with_scores(query, k=4):

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    db = load_vector_store()

    results = db.similarity_search_with_score(
        query=query,
        k=k
    )

    return results


if __name__ == "__main__":

    create_vector_store()
