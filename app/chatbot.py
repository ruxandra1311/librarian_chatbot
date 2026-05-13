import json
import os
from openai import OpenAI
from pinecone import Pinecone

from app.functions import get_full_summary_by_title

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "librarian-book-summaries")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "__default__")

if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY")
if not PINECONE_API_KEY:
    raise ValueError("Missing PINECONE_API_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

MEMORY_TURNS = 4
chat_memory = []


def embed_query(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding


def retrieve_books(user_query: str, top_k: int = 3) -> list[dict]:
    query_vector = embed_query(user_query)

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=PINECONE_NAMESPACE,
        include_metadata=True,
    )

    matches = []
    for match in results.matches:
        md = match.metadata or {}
        raw_title = md.get("section_title", "Unknown title")
        clean_title = raw_title.replace("Title:", "").strip()

        matches.append(
            {
                "score": round(float(match.score), 4) if getattr(match, "score", None) is not None else None,
                "title": clean_title,
                "preview": md.get("text_preview", ""),
                "source": md.get("source", ""),
            }
        )
    return matches


def build_context(matches: list[dict]) -> str:
    if not matches:
        return "No relevant books found in the vector store."

    blocks = []
    for i, m in enumerate(matches, start=1):
        blocks.append(
            f"[{i}]\n"
            f"Title: {m['title']}\n"
            f"Score: {m['score']}\n"
            f"Preview: {m['preview']}\n"
            f"Source: {m['source']}"
        )
    return "\n\n".join(blocks)


def trim_memory():
    global chat_memory
    max_messages = MEMORY_TURNS * 2
    if len(chat_memory) > max_messages:
        chat_memory = chat_memory[-max_messages:]


def answer_user(user_query: str) -> str:
    matches = retrieve_books(user_query, top_k=3)

    if not matches:
        return "I do not have enough information in the provided context to answer that."

    rag_context = build_context(matches)

    # Step 1: Ask the model to choose exactly one title from retrieved context.
    selection_messages = [
        {
            "role": "system",
            "content": (
                "You are a book recommendation assistant. "
                "Use only the retrieved Pinecone context and recent chat memory. "
                "Do not ask follow-up questions. "
                "Do not use prior knowledge. "
                "Choose exactly one best book title from the retrieved results. "
                "Return only valid JSON in this format: "
                '{"title": "<exact title>", "reason": "<short reason>"}'
            ),
        }
    ]

    selection_messages.extend(chat_memory)

    selection_messages.append(
        {
            "role": "user",
            "content": (
                f"User request: {user_query}\n\n"
                f"Retrieved context:\n{rag_context}"
            ),
        }
    )

    selection_response = client.responses.create(
        model="gpt-4.1-mini",
        input=selection_messages,
    )

    raw_selection = selection_response.output_text.strip()

    try:
        selection = json.loads(raw_selection)
        chosen_title = selection["title"].strip()
        chosen_reason = selection.get("reason", "").strip()
    except Exception:
        # Fallback: safest choice is top Pinecone hit
        chosen_title = matches[0]["title"]
        chosen_reason = "It is the closest match from the retrieved results."

    # Step 2: Define the function tool
    tools = [
        {
            "type": "function",
            "name": "get_full_summary_by_title",
            "description": "Return the complete summary for a specific recommended book title.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "The exact title of the recommended book."
                    }
                },
                "required": ["title"],
                "additionalProperties": False,
            },
        }
    ]

    # Step 3: Ask the model to call the summary function for the already-chosen title
    tool_messages = [
        {
            "role": "system",
            "content": (
                "Call get_full_summary_by_title for the chosen book title. "
                "Do not answer normally before calling the function."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Chosen title: {chosen_title}\n"
                f"Reason: {chosen_reason}"
            ),
        },
    ]

    first_tool_response = client.responses.create(
        model="gpt-4.1-mini",
        input=tool_messages,
        tools=tools,
        tool_choice={
            "type": "function",
            "name": "get_full_summary_by_title",
        },
    )

    tool_items = list(first_tool_response.output)
    tool_outputs = []

    for item in tool_items:
        if item.type == "function_call" and item.name == "get_full_summary_by_title":
            args = json.loads(item.arguments)
            result = get_full_summary_by_title(args["title"])

            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(result),
                }
            )

    # Fallback if tool call didn't happen for some reason
    if not tool_outputs:
        result = get_full_summary_by_title(chosen_title)
        full_summary = result.get("full_summary", "No full summary found.")
    else:
        second_tool_response = client.responses.create(
            model="gpt-4.1-mini",
            previous_response_id=first_tool_response.id,
            input=tool_outputs,
        )

        # We still fetch the summary directly for deterministic formatting
        result = get_full_summary_by_title(chosen_title)
        full_summary = result.get("full_summary", "No full summary found.")

    # Step 4: Final conversational response
    final_messages = [
        {
            "role": "system",
            "content": (
                "You are a friendly book recommendation chatbot. "
                "Use only the provided information. "
                "Do not ask follow-up questions. "
                "Be conversational and helpful. "
                "Write two sections exactly:\n"
                "1. Recommendation\n"
                "2. Full Summary\n"
                "In Recommendation, briefly explain why the book fits. "
                "In Full Summary, include the complete summary provided."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User request: {user_query}\n\n"
                f"Chosen title: {chosen_title}\n"
                f"Why it fits: {chosen_reason}\n\n"
                f"Full summary:\n{full_summary}"
            ),
        },
    ]

    final_response = client.responses.create(
        model="gpt-4.1-mini",
        input=final_messages,
    )

    final_answer = final_response.output_text.strip()

    chat_memory.append({"role": "user", "content": user_query})
    chat_memory.append({"role": "assistant", "content": final_answer})
    trim_memory()

    return final_answer

def clear_memory():
    chat_memory.clear()

def main():
    print("BookBot CLI")
    print("Type 'exit' to quit, 'clear' to reset memory.\n")

    while True:
        user_query = input("You: ").strip()

        if user_query.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        if user_query.lower() == "clear":
            clear_memory()
            print("Bot: Memory cleared.\n")
            continue

        try:
            answer = answer_user(user_query)
            print(f"\nBot: {answer}\n")
        except Exception as e:
            print(f"\nBot: Sorry, something went wrong: {e}\n")

if __name__ == "__main__":
    main()
