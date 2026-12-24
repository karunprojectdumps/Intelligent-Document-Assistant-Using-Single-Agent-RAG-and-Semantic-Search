
from agents.document_agent import run_single_agent


def run_document_assistant(question):

    result = run_single_agent(question)

    print("\n========== FINAL ANSWER ==========")

    print(result["answer"])

    return result


if __name__ == "__main__":

    question = input(
        "\nAsk your document assistant: "
    )

    run_document_assistant(question)
