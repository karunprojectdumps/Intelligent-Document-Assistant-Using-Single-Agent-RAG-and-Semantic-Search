
# Intelligent Document Assistant Using Single-Agent RAG and Semantic Search

## Project Overview

The Intelligent Document Assistant is an AI-powered application that allows users to upload PDF documents and interact with them using natural language questions.

The application uses Retrieval-Augmented Generation (RAG), semantic search, and a single-agent architecture to retrieve relevant information from documents and generate context-aware responses.

It integrates a locally running Large Language Model (LLM) through Ollama, eliminating the need for paid OpenAI API services.

## Key Features

- PDF document uploading and processing.
- Single-agent architecture using LangChain.
- Retrieval-Augmented Generation (RAG).
- Semantic search using vector embeddings.
- Context-aware question answering.
- FAISS-based vector storage and retrieval.
- Local LLM inference using Ollama.
- Interactive chatbot interface using Streamlit.
- Document source references.
- Chat history support.
- No paid API key required.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Streamlit | Interactive user interface |
| LangChain | Agent framework and LLM integration |
| Hugging Face | Embedding model integration |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | 384-dimensional embedding model |
| FAISS | Vector storage and semantic search |
| Ollama | Local LLM execution |
| Llama 3.2:3B | Natural language answer generation |
| PyPDF | PDF text extraction |
| RecursiveCharacterTextSplitter | Document chunking |

## System Architecture

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[Document Loader]
    B --> C[Text Extraction]
    C --> D[Document Chunking]
    D --> E[Sentence Transformer Embeddings]
    E --> F[(FAISS Vector Store)]

    G[User Question] --> H[Single Document Agent]
    H --> I[Semantic Search Tool]
    I --> J[Query Embedding]
    J --> F
    F --> K[Relevant Document Chunks]
    K --> H
    H --> L[Ollama - Llama 3.2]
    L --> M[Context-Aware Answer]
    M --> N[Streamlit Interface]
```

## How It Works

### 1. Document Loading

PDF documents are uploaded and processed using PyPDF to extract textual information.

### 2. Document Chunking

Extracted text is divided into smaller chunks using RecursiveCharacterTextSplitter.

Chunking helps retrieve relevant information without passing the entire document to the language model.

### 3. Embedding Generation

The Hugging Face Sentence Transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

converts document chunks into 384-dimensional numerical vectors that represent their semantic meaning.

### 4. Vector Storage

FAISS stores and indexes the generated embeddings for efficient similarity-based retrieval.

### 5. Semantic Search

When a user submits a question, it is converted into a vector using the same embedding model.

FAISS compares the query vector with stored document vectors and retrieves the most relevant chunks based on semantic similarity.

### 6. Single-Agent Processing

A single LangChain agent coordinates the document retrieval process and uses the semantic search tool to obtain relevant context.

### 7. Answer Generation

Llama 3.2:3B, running locally through Ollama, generates an answer using the retrieved document context.

### 8. Response Display

The generated answer and relevant source references are displayed through the Streamlit chatbot interface.

## Why Single-Agent Architecture?

The application was initially designed using a multi-agent architecture and later refactored into a single-agent architecture.

Since the primary objective is document-based question answering, multiple independent agents are not necessary.

| Single-Agent | Multi-Agent |
|--------------|-------------|
| Simpler architecture | More complex architecture |
| Lower coordination overhead | Higher coordination overhead |
| Easier debugging | More difficult debugging |
| Fewer agent components | Multiple agent components |
| Suitable for document Q&A | Suitable for complex workflows |
| No independent validator | Independent validation possible |

The single-agent approach aims to reduce unnecessary LLM calls, simplify maintenance, and improve resource efficiency.

## Semantic Search vs Keyword Search

Keyword search primarily retrieves information based on matching words, whereas semantic search retrieves information based on meaning and context.

For example, consider an AWS documentation PDF.

**User Question:**

How can I convert an audio recording into written words?

**Expected Retrieved Topic:**

Amazon Transcribe

Even though the question does not explicitly mention Amazon Transcribe, semantic search can identify relevant document content based on the meaning of the question.

## Semantic Search Test Cases

| User Question | Expected Retrieved Topic |
|---------------|--------------------------|
| How can I rent virtual computers? | Amazon EC2 |
| How can I run code without managing servers? | AWS Lambda |
| How can I convert speech into written text? | Amazon Transcribe |
| How can I analyze data using SQL without managing servers? | Amazon Athena |
| How can I detect suspicious cloud activities? | Amazon GuardDuty |
| How can I deliver website content faster worldwide? | Amazon CloudFront |
| How can independent applications exchange messages? | Amazon SQS |

These test cases can be used to evaluate semantic retrieval using an AWS documentation PDF.

## Project Structure

```text
single_agent_rag/
|
|-- agents/
|   |-- __init__.py
|   |-- document_agent.py
|
|-- rag/
|   |-- __init__.py
|   |-- document_loader.py
|   |-- vector_store.py
|   |-- retriever.py
|   |-- answer_generator.py
|
|-- documents/
|   |-- sample.pdf
|
|-- vector_db/
|   |-- index.faiss
|   |-- index.pkl
|
|-- app.py
|-- main.py
|-- orchestrator.py
|-- embedding_test.py
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or above
- Git
- Ollama
- Internet connection for initial model downloads

### Step 1: Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Install Ollama

Download and install Ollama from:

https://ollama.com/download

Download the Llama 3.2 model:

```bash
ollama pull llama3.2:3b
```

Verify the installed model:

```bash
ollama list
```

Make sure Ollama is running before starting the application.

### Step 5: Add PDF Documents

Place PDF documents inside the `documents` folder.

### Step 6: Create the Vector Store

```bash
python -m rag.vector_store
```

This generates the FAISS vector index from the processed PDF documents.

### Step 7: Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## Testing Semantic Search

Run the retriever module:

```bash
python -m rag.retriever
```

Enter questions related to the uploaded documents and inspect the retrieved document chunks.

To evaluate retrieval quality, compare the retrieved chunks against the expected topics and source pages.

## Use Cases

- AI-powered document assistants.
- Educational question-answering systems.
- Technical documentation assistants.
- Enterprise knowledge management.
- Research document analysis.
- Employee knowledge assistants.
- Policy and procedure document search.

## Advantages

- No paid LLM API subscription required.
- Local language model execution.
- Meaning-based information retrieval.
- Simplified agent architecture.
- Modular Python implementation.
- Reduced dependency on external AI services.
- Improved document information accessibility.

## Limitations

- Answer quality depends on retrieved document context.
- Local inference speed depends on available hardware.
- Scanned PDFs may require additional OCR support.
- Semantic search may retrieve irrelevant chunks.
- LLM-generated answers may contain inaccuracies.
- Independent answer validation is not included.

## Future Enhancements

- Support for DOCX, TXT, and CSV documents.
- OCR support for scanned PDF documents.
- Hybrid search using keyword and semantic search.
- Document reranking.
- Retrieval relevance filtering.
- Conversation memory.
- FastAPI backend integration.
- User authentication.
- Docker deployment.
- Automated RAG evaluation.
- Cloud deployment.

## Learning Outcomes

Through this project, I gained practical experience in:

- Generative AI application development.
- Retrieval-Augmented Generation.
- Single-agent and multi-agent architectures.
- Semantic search and vector embeddings.
- Vector databases and similarity search.
- LangChain tool calling.
- Local LLM integration.
- Prompt engineering.
- Document processing and chunking.
- Python application development.

## Author

**Kola Karun Kumar**

- GitHub: https://github.com/karunprojectdumps
- LinkedIn: https://www.linkedin.com/in/kola-karun-kumar-788288256/

## Acknowledgements

- LangChain
- Hugging Face
- Sentence Transformers
- FAISS
- Ollama
- Meta Llama
- Streamlit

---

If you find this project useful, consider giving the repository a star.
