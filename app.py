"""Minimal web demo:  streamlit run app.py"""

import re
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from astro_agent import build_graph

load_dotenv()
st.set_page_config(page_title="Exoplanet Analyst", page_icon="🪐")
st.title("🪐 Exoplanet Analyst")
st.caption("A LangGraph agent that queries the NASA Exoplanet Archive and cites every number.")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph(checkpointer=InMemorySaver())
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []


def render(answer: str, trace: list[str]) -> None:
    if trace:
        with st.expander(f"Agent steps ({len(trace)} tool calls)"):
            st.code("\n".join(trace))
    st.markdown(answer)
    for path in re.findall(r"saved to `([^`]+\.png)`", answer):
        st.image(path)


for role, answer, trace in st.session_state.history:
    with st.chat_message(role):
        render(answer, trace) if role == "assistant" else st.markdown(answer)

examples = ["How many planets were found by each discovery method?",
            "Plot planet radius vs orbital period on log axes",
            "What's the median orbital period of TESS planets?"]
q = st.chat_input("Ask about exoplanets…") or next(
    (e for e in examples if st.sidebar.button(e)), None)

if q:
    st.session_state.history.append(("user", q, []))
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"), st.spinner("Querying the archive…"):
        trace, answer = [], ""
        config = {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 25}
        for update in st.session_state.graph.stream({"messages": [("user", q)]}, config, stream_mode="updates"):
            for node, data in update.items():
                if node == "agent":
                    for c in getattr(data["messages"][-1], "tool_calls", []) or []:
                        trace.append(f"{c['name']}({c['args']})")
                elif node == "cite":
                    answer = data["messages"][-1].content
        render(answer, trace)
    st.session_state.history.append(("assistant", answer, trace))
