# 🪐 Exoplanet Analyst: a LangGraph agent with traceable answers

Ask questions about exoplanets in plain English. The agent writes ADQL queries against the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), runs pandas analysis, makes plots,
and **every number in its answer comes with a source**: the exact query, row count, retrieval time,
and a link to re-run it.

```
you> What's the median orbital period of planets found by TESS?
  → query_archive(adql="SELECT pl_orbper FROM pscomppars WHERE disc_facility LIKE '%TESS%'")
  → analyze_dataset(dataset_id='ds1', code="result = df['pl_orbper'].median()")

The median orbital period of TESS planets is about N days (ds1). ...

---
Sources
- [ds1] NASA Exoplanet Archive (TAP), table pscomppars, N rows, retrieved 2026-12-15 ...
  ADQL: SELECT TOP 5000 pl_orbper FROM pscomppars WHERE ...   [Re-run this query]
- [ds1 → analysis] pandas: result = df['pl_orbper'].median()
```

## Why I built it

LLMs are good at turning questions into queries, but bad at telling you where a number came from.
I wanted an agent whose answers can be checked by anyone, which matters for any data product people make
decisions with. The citations are **not written by the LLM**: they're built from the tool execution
trace, so they can't be hallucinated.

## How it works

```mermaid
flowchart LR
    S([START]) --> A[agent<br/>LLM + tools]
    A -- tool calls --> T[tools<br/>query / analyze / plot]
    T --> A
    A -- final answer --> C[cite<br/>deterministic sources]
    C --> E([END])
```

| Piece | What it does |
|---|---|
| `astro_agent/graph.py` | Custom `StateGraph`: an agent ↔ tools loop, then a plain-Python `cite` node |
| `astro_agent/tools.py` | 4 tools. Each returns `(content, artifact)`: the LLM sees the content, the graph keeps the artifact (provenance) |
| `astro_agent/archive.py` | TAP client, query guard (SELECT-only, auto `TOP 5000`), dataset cache |
| `evals/` | 8 questions scored against ground truth computed live from the archive |
| `tests/` | Offline tests with a scripted fake LLM and mocked archive (no keys or network needed) |

**Design choices**
- **Custom graph instead of the prebuilt `create_agent`**: I needed a post-processing node (`cite`) that runs after the loop, and wanted the control flow explicit.
- **Provenance through `ToolMessage.artifact`**: tool outputs carry a hidden record the model never sees, so the sources section is assembled from what actually ran.
- **DataFrames stay out of graph state**: results are cached by `dataset_id` and only ids and previews go into the message history. That keeps prompts small and state serializable.
- **Errors go back to the model**: a bad query returns the archive's error text so the agent can fix it and retry, instead of crashing.
- **Provider-agnostic**: `init_chat_model` means one env var switches between Groq, Gemini, OpenAI, Anthropic or a local model.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # paste your free Groq key from console.groq.com
python cli.py               # terminal chat with live tool trace
streamlit run app.py        # web demo
pytest -q                   # offline tests
python -m evals.run_evals   # live accuracy eval
```

Example questions:
- How many planets were found by each discovery method? Plot it as a bar chart.
- Plot planet radius vs orbital period on log axes.
- Which discovery method finds the smallest planets on average?
- How many potentially temperate planets are there (equilibrium temperature 200–320 K)?

## Evaluation

`python -m evals.run_evals` compares the agent's answers to ground truth from direct queries:

| Metric | Result |
|---|---|
| Accuracy (8 questions) | 6/8 (75%) |
| Avg tool calls / question | 1.5 |
| Avg latency | 9.8 s |

Misses: "In which year were the most exoplanets discovered?" and "How many host stars have more than 5 known planets?". Both need grouping and ranking, which is the next thing to improve.
## Limitations and next steps

- `analyze_dataset` runs model-written pandas code with a restricted namespace and a blocklist. That's fine for a local demo but **not a real sandbox**; production would use a container or a restricted-execution service.
- Only the `pscomppars` table is curated; the `ps` table (one row per publication) would allow comparing measurements across papers.
- Next: a "verify" node that re-runs the key query independently before answering, a human-in-the-loop interrupt before expensive queries, and LangSmith tracing.
