
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Documents folder
DOCUMENTS_PATH = BASE_DIR / "documents"


def load_documents():

    DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)

    documents = []

    pdf_files = list(DOCUMENTS_PATH.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in documents folder.")
        return documents

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        try:
            loader = PyPDFLoader(str(pdf_file))
            pages = loader.load()

            for page in pages:

                if page.page_content.strip():

                    page.metadata["file_name"] = pdf_file.name

                    documents.append(page)

        except Exception as error:
            print(f"Error loading {pdf_file.name}: {error}")

    print(f"Total pages loaded: {len(documents)}")

    return documents


def split_documents(documents):

    if not documents:
        print("No documents available for chunking.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


if __name__ == "__main__":

    docs = load_documents()

    chunks = split_documents(docs)

    for i, chunk in enumerate(chunks[:3]):

        print(f"\nChunk {i + 1}:")

        print(chunk.page_content[:300])

        print(f"Metadata: {chunk.metadata}")
