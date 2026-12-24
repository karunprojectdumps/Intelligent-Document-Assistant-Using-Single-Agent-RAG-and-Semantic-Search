
from orchestrator import run_document_assistant


def main():

    print("=" * 50)
    print("Intelligent Document Assistant")
    print("Single-Agent RAG with Semantic Search")
    print("=" * 50)

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")
            break

        if not question:
            continue

        try:

            run_document_assistant(question)

        except Exception as error:

            print(f"Error: {error}")


if __name__ == "__main__":

    main()
