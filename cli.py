"""Chat with the agent in your terminal. Shows each tool call as it happens.

    python cli.py
    python cli.py "How many planets has TESS discovered?"
"""

import sys
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from astro_agent import build_graph


def ask(graph, question: str, thread_id: str) -> None:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
    for update in graph.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
        for node, data in update.items():
            if node == "agent":
                for call in getattr(data["messages"][-1], "tool_calls", []) or []:
                    args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                    print(f"  → {call['name']}({args[:200]})")
            elif node == "cite":
                print("\n" + data["messages"][-1].content + "\n")


def main() -> None:
    load_dotenv()
    graph = build_graph(checkpointer=InMemorySaver())  # memory lets you ask follow-ups
    thread_id = str(uuid.uuid4())
    if len(sys.argv) > 1:
        ask(graph, " ".join(sys.argv[1:]), thread_id)
        return
    print("Exoplanet analyst. Ask a question (Ctrl+C to quit).\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            ask(graph, q, thread_id)


if __name__ == "__main__":
    main()
