
from rag.vector_store import semantic_search_with_scores


# Retrieve relevant document chunks
def retrieve_documents(question, k=4):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    results = semantic_search_with_scores(
        query=question,
        k=k
    )

    retrieved_documents = []

    for document, score in results:

        retrieved_documents.append({
            "content": document.page_content,
            "source": document.metadata.get(
                "file_name",
                document.metadata.get("source", "Unknown")
            ),
            "page": document.metadata.get("page", 0) + 1,
            "distance_score": float(score)
        })

    return retrieved_documents


# Prepare retrieved context for the LLM
def build_context(documents):

    if not documents:
        return ""

    context_parts = []

    for i, document in enumerate(documents, start=1):

        context_parts.append(
            f"Reference {i}\n"
            f"Source: {document['source']}\n"
            f"Page: {document['page']}\n"
            f"Content: {document['content']}"
        )

    return "\n\n".join(context_parts)


# Search documents and return structured results
def search_documents(question, k=4):

    documents = retrieve_documents(question, k)

    context = build_context(documents)

    return {
        "question": question,
        "context": context,
        "documents": documents
    }


if __name__ == "__main__":

    question = input("Ask a question about your PDFs: ")

    results = search_documents(question)

    print("\nRelevant Information:\n")

    for i, document in enumerate(
        results["documents"], start=1
    ):

        print(f"\nResult {i}:")

        print(document["content"])

        print("Source:", document["source"])

        print("Page:", document["page"])

        print(
            "Distance Score:",
            round(document["distance_score"], 4)
        )
