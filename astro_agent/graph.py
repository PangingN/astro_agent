"""The LangGraph agent.

    START -> agent --(tool calls?)--> tools -> agent ... --(done)--> cite -> END

`cite` is a plain Python node: it reads the provenance artifacts that the tools
attached to their ToolMessages during this turn and appends a Sources section.
The LLM never writes citations itself, so it can't make them up.
"""

from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from .tools import TOOLS

# Any provider string that init_chat_model understands works here, e.g.
# "groq:openai/gpt-oss-120b" or "google_genai:<gemini model>" (needs langchain-google-genai).
DEFAULT_MODEL = "groq:openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a careful astronomy data analyst with tools for the NASA Exoplanet Archive.

Rules:
- Every number you report must come from a tool result in this conversation. Never use memory for data.
- If unsure of a column name, call list_columns first.
- Prefer computing counts/averages directly in ADQL. Use analyze_dataset for medians, percentiles,
  correlations or anything ADQL can't do. Use plot_dataset when the user asks for a plot or a trend.
- If a query fails, read the error, fix the ADQL, and retry (at most 3 times).
- When you state a number, mention the dataset_id it came from, like (ds2).
- Do NOT write a sources or references list; one is added automatically.
- Keep answers short: lead with the answer, then one or two sentences of context or caveats
  (e.g. missing values, M*sin(i) masses, selection bias of discovery methods).
- If the archive can't answer the question, say so plainly."""


class AgentState(MessagesState):
    sources: list[dict]


def _text(content) -> str:
    """Some providers return a list of content blocks instead of a string."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def format_sources(records: list[dict]) -> str:
    lines = []
    for r in records:
        if r["kind"] == "query":
            lines.append(f"- **[{r['dataset_id']}]** {r['source']}, table `{r['table']}`, "
                         f"{r['rows']} rows{' (⚠️ hit row limit, may be incomplete)' if r.get('truncated') else ''}, "
                         f"retrieved {r['retrieved_at']}  \n"
                         f"  ADQL: `{r['adql']}`  \n  [Re-run this query]({r['url']})")
        elif r["kind"] == "analysis":
            code = r["code"].replace("\n", "; ")
            lines.append(f"- **[{r['dataset_id']} → analysis]** pandas: `{code}`")
        elif r["kind"] == "plot":
            lines.append(f"- **[{r['dataset_id']} → plot]** saved to `{r['path']}`")
    return "\n\n---\n**Sources**\n" + "\n".join(lines) if lines else ""


def build_graph(model: BaseChatModel | None = None, checkpointer=None):
    if model is None:
        kwargs = {"temperature": 0}
        rpm = os.getenv("ASTRO_AGENT_RPM")  # set this to stay under a free tier's requests-per-minute cap
        if rpm:
            kwargs["rate_limiter"] = InMemoryRateLimiter(requests_per_second=float(rpm) / 60, max_bucket_size=1)
        model = init_chat_model(os.getenv("ASTRO_AGENT_MODEL", DEFAULT_MODEL), **kwargs)
    llm = model.bind_tools(TOOLS)
    # "any" = the model MUST call at least one tool. Used for the first step of every
    # question so it can't skip the archive and answer from memory.
    llm_must_use_tool = model.bind_tools(TOOLS, tool_choice="any")

    def agent(state: AgentState) -> dict:
        used_tool_this_turn = False
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage):
                used_tool_this_turn = True
                break
        chosen = llm if used_tool_this_turn else llm_must_use_tool
        response = chosen.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [response]}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "cite"

    def cite(state: AgentState) -> dict:
        # Collect artifacts from tool calls made since the latest user message.
        records = []
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage) and msg.artifact and msg.artifact.get("kind") in ("query", "analysis", "plot"):
                records.append(msg.artifact)
        records.reverse()
        final = state["messages"][-1]
        answer = _text(final.content)
        if not records:
            answer += ("\n\n⚠️ _No archive data was used for this answer. "
                       "Any numbers above are unverified._")
        # Same id => the add_messages reducer replaces the message instead of appending.
        return {"messages": [AIMessage(content=answer + format_sources(records), id=final.id)],
                "sources": records}

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("cite", cite)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "cite": "cite"})
    g.add_edge("tools", "agent")
    g.add_edge("cite", END)
    return g.compile(checkpointer=checkpointer)
