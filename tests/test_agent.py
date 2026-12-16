"""Offline tests: a scripted fake LLM + a mocked archive, so no API keys or network needed."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from astro_agent import archive, build_graph
from astro_agent.archive import QueryError, validate_adql

FAKE_CSV = """pl_name,discoverymethod,pl_orbper,pl_rade
a b,Transit,3.5,1.2
c b,Transit,10.0,2.5
d b,Radial Velocity,365.0,
e b,Microlensing,1200.0,11.0
"""


class ScriptedModel(BaseChatModel):
    """Returns pre-written AIMessages in order, ignoring its input."""
    responses: list[AIMessage]
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.responses[self.i]
        self.i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture(autouse=True)
def mock_archive(monkeypatch, tmp_path):
    archive.reset_datasets()
    seen = []
    monkeypatch.setattr(archive, "_fetch_csv", lambda q: seen.append(q) or FAKE_CSV)
    monkeypatch.setattr("astro_agent.tools.OUTPUT_DIR", tmp_path)
    return seen


def call(name, args, id_):
    return {"name": name, "args": args, "id": id_, "type": "tool_call"}


def test_query_then_analysis_produces_deterministic_sources(mock_archive):
    model = ScriptedModel(responses=[
        AIMessage("", tool_calls=[call("query_archive", {"adql": "select pl_name, pl_orbper from pscomppars"}, "1")]),
        AIMessage("", tool_calls=[call("analyze_dataset", {"dataset_id": "ds1", "code": "result = df['pl_orbper'].median()"}, "2")]),
        AIMessage("The median orbital period is 187.5 days (ds1)."),
    ])
    out = build_graph(model).invoke({"messages": [("user", "median period?")]})
    answer = out["messages"][-1].content

    assert "187.5" in answer
    assert "**Sources**" in answer and "[ds1]" in answer and "df['pl_orbper'].median()" in answer
    assert [s["kind"] for s in out["sources"]] == ["query", "analysis"]
    assert "TOP 20000" in mock_archive[0]  # row cap was injected
    # the analysis tool really computed the median of the fake data
    tool_msgs = [m for m in out["messages"] if m.type == "tool"]
    assert "187.5" in tool_msgs[1].content


def test_plot_tool_writes_png(tmp_path):
    model = ScriptedModel(responses=[
        AIMessage("", tool_calls=[call("query_archive", {"adql": "select * from pscomppars"}, "1")]),
        AIMessage("", tool_calls=[call("plot_dataset", {"dataset_id": "ds1", "x": "pl_orbper", "y": "pl_rade", "logx": True}, "2")]),
        AIMessage("Here is the plot."),
    ])
    out = build_graph(model).invoke({"messages": [("user", "plot it")]})
    assert list(tmp_path.glob("plot_*.png"))
    assert out["sources"][-1]["kind"] == "plot"


def test_answer_without_tools_is_flagged():
    model = ScriptedModel(responses=[AIMessage("Hi! Ask me about exoplanets.")])
    out = build_graph(model).invoke({"messages": [("user", "hello")]})
    assert "No archive data was used" in out["messages"][-1].content


def test_bad_tool_input_is_reported_back_to_model():
    model = ScriptedModel(responses=[
        AIMessage("", tool_calls=[call("analyze_dataset", {"dataset_id": "ds9", "code": "result = 1"}, "1")]),
        AIMessage("", tool_calls=[call("analyze_dataset", {"dataset_id": "ds9", "code": "import os"}, "2")]),
        AIMessage("Sorry, I couldn't do that."),
    ])
    out = build_graph(model).invoke({"messages": [("user", "x")]})
    tool_msgs = [m.content for m in out["messages"] if m.type == "tool"]
    assert "Unknown dataset_id" in tool_msgs[0]
    assert out["sources"] == []


@pytest.mark.parametrize("bad", [
    "delete from pscomppars",
    "select * from pscomppars; drop table ps",
    "update pscomppars set pl_name='x'",
])
def test_validate_rejects_non_select(bad):
    with pytest.raises(QueryError):
        validate_adql(bad)


def test_validate_keeps_existing_top_and_handles_distinct():
    assert validate_adql("SELECT TOP 10 pl_name FROM pscomppars") == "SELECT TOP 10 pl_name FROM pscomppars"
    assert validate_adql("select distinct hostname from pscomppars").lower().startswith("select distinct top 20000")


def test_truncation_is_flagged(monkeypatch):
    monkeypatch.setattr(archive, "_fetch_csv", lambda q: "x\n1\n2\n")
    _, _, prov = archive.run_adql("select top 2 x from pscomppars")
    assert prov["truncated"] is True
    _, _, prov = archive.run_adql("select top 10 x from pscomppars")
    assert prov["truncated"] is False
