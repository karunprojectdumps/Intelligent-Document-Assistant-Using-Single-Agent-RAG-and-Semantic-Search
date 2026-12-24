
import streamlit as st
from pathlib import Path

from orchestrator import run_document_assistant
from rag.vector_store import create_vector_store
from rag.document_loader import DOCUMENTS_PATH


# Page configuration
st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📚",
    layout="wide"
)


# Application title
st.title("📚 Intelligent Document Assistant")

st.caption(
    "Single-Agent RAG with Semantic Search "
    "powered by Python, LangChain, FAISS and Ollama"
)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.header("📂 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if uploaded_files:

            try:

                DOCUMENTS_PATH.mkdir(
                    parents=True,
                    exist_ok=True
                )

                for uploaded_file in uploaded_files:

                    file_name = Path(uploaded_file.name).name

                    file_path = DOCUMENTS_PATH / file_name

                    file_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                with st.spinner(
                    "Creating embeddings and vector database..."
                ):

                    create_vector_store()

                st.success(
                    "Documents processed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

        else:

            st.warning(
                "Please upload PDF documents first."
            )

    st.divider()

    # Available documents
    st.subheader("Available Documents")

    pdf_files = list(
        DOCUMENTS_PATH.glob("*.pdf")
    )

    if pdf_files:

        for pdf_file in pdf_files:

            st.write(f"📄 {pdf_file.name}")

        st.caption(
            f"Total documents: {len(pdf_files)}"
        )

    else:

        st.info("No documents available.")

    st.divider()

    # Clear conversation
    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    # Project information
    st.subheader("Project Information")

    st.write("🔹 Single-Agent Architecture")
    st.write("🔹 Semantic Search")
    st.write("🔹 Retrieval Augmented Generation")
    st.write("🔹 Sentence Transformer Embeddings")
    st.write("🔹 FAISS Vector Database")
    st.write("🔹 LangChain Tool Calling")
    st.write("🔹 Ollama Llama 3.2")
    st.write("🔹 Local AI Processing")


# Welcome message
if not st.session_state.messages:

    st.info(
        "Upload your PDF documents, click Process Documents, "
        "and start asking questions about your documents."
    )


# Display previous conversations
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("retrieved_contexts"):

            with st.expander("View Retrieved References"):

                for context in message["retrieved_contexts"]:

                    st.text(context)

                    st.divider()


# User input
question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    # Display user question
    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })


    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                result = run_document_assistant(question)

                answer = result["answer"]

                retrieved_contexts = result.get(
                    "retrieved_contexts",
                    []
                )

                st.markdown(answer)

                if retrieved_contexts:

                    with st.expander(
                        "View Retrieved References"
                    ):

                        for context in retrieved_contexts:

                            st.text(context)

                            st.divider()

                else:

                    st.warning(
                        "No document references were retrieved."
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "retrieved_contexts": retrieved_contexts
                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )
