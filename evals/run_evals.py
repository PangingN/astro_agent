"""Score the agent against ground truth computed live from the archive.

    python -m evals.run_evals

For each question we run the 'truth' ADQL directly (so answers stay correct as
the archive grows), run the agent, and pass it if any number in the agent's answer
(before the Sources section) matches within tolerance. Also records tool calls and latency.
Note: ~8 questions x ~3-5 LLM calls each, so watch free-tier daily limits.
"""

import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from astro_agent import archive, build_graph

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers_in(text: str) -> list[float]:
    body = text.split("**Sources**")[0]
    body = re.sub(r"\(ds\d+\)|ds\d+", " ", body)  # don't count dataset ids
    return [float(n.replace(",", "")) for n in NUM.findall(body) if n.replace(",", "").strip(".-")]


def matches(truth: float, candidates: list[float], tol: float) -> bool:
    return any(abs(c - truth) <= max(tol * abs(truth), 0.5 if tol == 0 else 0) for c in candidates)


def main() -> None:
    load_dotenv()
    cases = json.loads((Path(__file__).parent / "questions.json").read_text())
    graph = build_graph()
    results = []
    for case in cases:
        _, truth_df, _ = archive.run_adql(case["truth_adql"])
        truth = float(truth_df["v"].iloc[0])
        t0 = time.time()
        try:
            out = graph.invoke({"messages": [("user", case["question"])]}, {"recursion_limit": 25})
            answer = out["messages"][-1].content
            n_tools = sum(1 for m in out["messages"] if m.type == "tool")
        except Exception as e:  # rate limits, provider errors, recursion limit
            answer, n_tools = f"ERROR: {e}", 0
        secs = time.time() - t0
        ok = matches(truth, numbers_in(answer), case["tolerance"])
        results.append({"question": case["question"], "truth": truth, "pass": ok,
                        "tool_calls": n_tools, "seconds": round(secs, 1), "answer": answer})
        print(f"{'PASS' if ok else 'FAIL'}  {secs:5.1f}s  {n_tools} tools  truth={truth:g}  {case['question']}")
        time.sleep(2)  # be gentle with free-tier rate limits

    n = len(results)
    passed = sum(r["pass"] for r in results)
    print(f"\nAccuracy: {passed}/{n} ({passed / n:.0%}) | "
          f"avg tool calls {sum(r['tool_calls'] for r in results) / n:.1f} | "
          f"avg latency {sum(r['seconds'] for r in results) / n:.1f}s")
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Details written to {out_path}")


if __name__ == "__main__":
    main()
