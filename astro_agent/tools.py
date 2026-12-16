"""Tools the agent can call.

Each tool returns (content, artifact): `content` is what the LLM reads,
`artifact` is a provenance record the LLM never sees but the graph uses
to build the Sources section deterministically.
"""

from __future__ import annotations

import builtins
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from . import archive

OUTPUT_DIR = Path(os.getenv("ASTRO_AGENT_OUTPUT_DIR", "outputs"))

_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
                 "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip"]
}
_BLOCKED = re.compile(r"import|__|\bopen\b|\beval\b|\bexec\b|\bos\.|\bsys\.|subprocess|to_csv|to_pickle")


@tool(response_format="content_and_artifact")
def list_columns() -> tuple[str, dict]:
    """List the columns of the pscomppars table (confirmed exoplanets) with units.
    Call this before writing a query if you are unsure of a column name."""
    lines = [f"- {col}: {desc}" for col, desc in archive.COLUMNS.items()]
    return "Table pscomppars (one row per confirmed planet):\n" + "\n".join(lines), {"kind": "schema"}


@tool(response_format="content_and_artifact")
def query_archive(adql: str) -> tuple[str, dict]:
    """Run an ADQL query against the NASA Exoplanet Archive and cache the result.

    Use table `pscomppars`. ADQL is like SQL but uses `SELECT TOP n` instead of LIMIT.
    Prefer doing counts and averages in ADQL (count(*), avg(col), group by).
    Example: SELECT discoverymethod, count(*) AS n FROM pscomppars GROUP BY discoverymethod
    Returns a dataset_id you can pass to analyze_dataset or plot_dataset.
    """
    try:
        dataset_id, df, prov = archive.run_adql(adql)
    except Exception as e:  # report errors to the model so it can fix its query
        return f"Query failed: {e}\nFix the ADQL and try again.", {"kind": "error"}
    preview = df.head(15).to_string(index=False, max_colwidth=40)
    more = f"\n... ({len(df) - 15} more rows)" if len(df) > 15 else ""
    if prov.get("truncated"):
        more += (f"\nWARNING: the result hit the row limit ({len(df)} rows), so it is probably incomplete. "
                 "Say so in your answer, or rewrite the query (aggregate in ADQL, or raise TOP).")
    content = (f"dataset_id={dataset_id} | {len(df)} rows | columns: {', '.join(df.columns)}\n"
               f"{preview}{more}")
    return content, prov


@tool(response_format="content_and_artifact")
def analyze_dataset(dataset_id: str, code: str) -> tuple[str, dict]:
    """Run short pandas code on a cached dataset for things ADQL can't do easily
    (medians, percentiles, correlations, derived columns).

    The DataFrame is available as `df`, plus `pd` and `np`. Assign your answer to
    a variable named `result`. No imports or file access.
    Example code: result = df['pl_orbper'].median()
    """
    try:
        df = archive.get_dataset(dataset_id).copy()
    except KeyError as e:
        return str(e), {"kind": "error"}
    if _BLOCKED.search(code):
        return "Code rejected: imports, dunder access and file/system calls are not allowed.", {"kind": "error"}
    scope = {"df": df, "pd": pd, "np": np, "__builtins__": _SAFE_BUILTINS}
    try:
        exec(code, scope)  # noqa: S102 - guarded above; see README "Limitations"
    except Exception as e:
        return f"Code error: {type(e).__name__}: {e}", {"kind": "error"}
    if "result" not in scope:
        return "No `result` variable was set. Assign your answer to `result`.", {"kind": "error"}
    out = scope["result"]
    text = out.to_string() if isinstance(out, (pd.DataFrame, pd.Series)) else repr(out)
    if len(text) > 2000:
        text = text[:2000] + "\n... (truncated)"
    return f"result:\n{text}", {"kind": "analysis", "dataset_id": dataset_id, "code": code.strip()}


@tool(response_format="content_and_artifact")
def plot_dataset(dataset_id: str, x: str, y: str | None = None, kind: str = "scatter",
                 logx: bool = False, logy: bool = False, title: str = "") -> tuple[str, dict]:
    """Make a plot from a cached dataset and save it as a PNG.

    kind: 'scatter' (needs x and y), 'hist' (x only), or 'bar' (x = category column, y = value column).
    Use logx/logy for quantities spanning orders of magnitude (periods, masses, radii).
    """
    try:
        df = archive.get_dataset(dataset_id)
    except KeyError as e:
        return str(e), {"kind": "error"}
    missing = [c for c in (x, y) if c and c not in df.columns]
    if missing:
        return f"Columns not in dataset {dataset_id}: {missing}. Available: {list(df.columns)}", {"kind": "error"}
    if kind in ("scatter", "bar") and not y:
        return f"kind='{kind}' needs a y column.", {"kind": "error"}

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    if kind == "scatter":
        d = df[[x, y]].dropna()
        ax.scatter(d[x], d[y], s=8, alpha=0.6)
        ax.set_ylabel(archive.COLUMNS.get(y, y))
    elif kind == "hist":
        d = df[x].dropna()
        bins = np.logspace(np.log10(d[d > 0].min()), np.log10(d.max()), 40) if logx else 40
        ax.hist(d, bins=bins)
        ax.set_ylabel("Count")
    elif kind == "bar":
        d = df[[x, y]].dropna()
        ax.bar(d[x].astype(str), d[y])
        ax.set_ylabel(archive.COLUMNS.get(y, y))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    else:
        plt.close(fig)
        return "kind must be 'scatter', 'hist' or 'bar'.", {"kind": "error"}
    ax.set_xlabel(archive.COLUMNS.get(x, x))
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_title(title or f"{y or 'count'} vs {x}")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"plot_{len(list(OUTPUT_DIR.glob('plot_*.png'))) + 1}.png"
    fig.savefig(path)
    plt.close(fig)
    return f"Saved plot to {path} ({len(d)} points).", {"kind": "plot", "dataset_id": dataset_id, "path": str(path)}


TOOLS = [list_columns, query_archive, analyze_dataset, plot_dataset]
