"""Thin client for the NASA Exoplanet Archive TAP service.

Every query returns the data *and* a provenance record (exact ADQL, URL,
row count, timestamp) so the agent can cite where each number came from.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from urllib.parse import urlencode

import pandas as pd
import requests

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
DEFAULT_TABLE = "pscomppars"  # one row per confirmed planet, best-available values
MAX_ROWS = 20000  # pscomppars has ~6-7k rows, so this fetches the whole table if needed
TIMEOUT_S = 60

# Curated subset of pscomppars columns. Giving the model a fixed list (with units)
# stops it from inventing column names.
COLUMNS: dict[str, str] = {
    "pl_name": "Planet name",
    "hostname": "Host star name",
    "discoverymethod": "Discovery method, e.g. 'Transit', 'Radial Velocity', 'Microlensing', 'Imaging'",
    "disc_year": "Discovery year",
    "disc_facility": "Discovery facility, e.g. 'Kepler', 'Transiting Exoplanet Survey Satellite (TESS)'",
    "pl_orbper": "Orbital period [days]",
    "pl_orbsmax": "Orbit semi-major axis [AU]",
    "pl_orbeccen": "Orbital eccentricity",
    "pl_rade": "Planet radius [Earth radii]",
    "pl_bmasse": "Planet mass or M*sin(i) [Earth masses]",
    "pl_eqt": "Equilibrium temperature [K]",
    "pl_insol": "Insolation flux [Earth flux]",
    "st_teff": "Stellar effective temperature [K]",
    "st_rad": "Stellar radius [Solar radii]",
    "st_mass": "Stellar mass [Solar masses]",
    "sy_dist": "Distance to system [parsecs]",
    "sy_snum": "Number of stars in system",
    "sy_pnum": "Number of planets in system",
    "ra": "Right ascension [deg]",
    "dec": "Declination [deg]",
}

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|grant|truncate)\b", re.I)

# In-process cache of fetched tables, keyed by dataset id ("ds1", "ds2", ...).
# Kept out of graph state on purpose: DataFrames are large and not JSON-serializable.
_DATASETS: dict[str, pd.DataFrame] = {}


class QueryError(ValueError):
    """Raised for queries we refuse to run or that the archive rejects."""


def validate_adql(adql: str, max_rows: int = MAX_ROWS) -> str:
    """Allow a single read-only SELECT and cap the row count with TOP."""
    q = adql.strip().rstrip(";").strip()
    if ";" in q:
        raise QueryError("Only one statement is allowed.")
    if not re.match(r"^select\b", q, re.I):
        raise QueryError("Only SELECT queries are allowed.")
    if _FORBIDDEN.search(q):
        raise QueryError("Only read-only queries are allowed.")
    if not re.search(r"\btop\s+\d+", q, re.I):
        # ADQL syntax: SELECT [DISTINCT] TOP n ...
        q = re.sub(r"^select\s+(distinct\s+)?", lambda m: f"{m.group(0)}TOP {max_rows} ", q, count=1, flags=re.I)
    return q


def _fetch_csv(adql: str) -> str:
    """Network call, kept separate so tests can replace it."""
    resp = requests.get(TAP_URL, params={"query": adql, "format": "csv"}, timeout=TIMEOUT_S)
    if resp.status_code != 200 or resp.text.lstrip().startswith("<"):
        # TAP errors come back as XML (VOTable) with a message inside
        msg = re.sub(r"<[^>]+>", " ", resp.text)
        raise QueryError(f"Archive rejected the query: {' '.join(msg.split())[:400]}")
    return resp.text


def run_adql(adql: str) -> tuple[str, pd.DataFrame, dict]:
    """Run a query, cache the result, return (dataset_id, dataframe, provenance)."""
    q = validate_adql(adql)
    df = pd.read_csv(io.StringIO(_fetch_csv(q)))
    dataset_id = f"ds{len(_DATASETS) + 1}"
    _DATASETS[dataset_id] = df
    table = re.search(r"\bfrom\s+([\w.]+)", q, re.I)
    top = re.search(r"\btop\s+(\d+)", q, re.I)
    provenance = {
        "kind": "query",
        "dataset_id": dataset_id,
        "source": "NASA Exoplanet Archive (TAP)",
        "table": table.group(1) if table else "unknown",
        "adql": q,
        "url": f"{TAP_URL}?{urlencode({'query': q, 'format': 'csv'})}",
        "rows": len(df),
        # If we got exactly TOP n rows back, there were probably more we didn't fetch.
        "truncated": bool(top) and len(df) >= int(top.group(1)),
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return dataset_id, df, provenance


def get_dataset(dataset_id: str) -> pd.DataFrame:
    if dataset_id not in _DATASETS:
        known = ", ".join(_DATASETS) or "none yet"
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Known: {known}. Run query_archive first.")
    return _DATASETS[dataset_id]


def reset_datasets() -> None:
    _DATASETS.clear()
