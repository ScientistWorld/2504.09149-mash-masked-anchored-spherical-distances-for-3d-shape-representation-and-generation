"""Rank every audited entry against the reference (pure Python; runs on the login node).

rank = sum_e weight_e * sum_m coefficient_m * improvement_m, improvement = value - ref
(higher is better) or ref - value (lower is better); ref = the reference method's
held-out scores in scoring/scores_test.json.  Paired standard errors use the
per-case differences against the reference on identical held-out inputs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
NOTES = WORKSPACE / "notes" / "hardening"
REF_RUN = "mash"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def coeffs(reference: dict) -> dict:
    out = {}
    for exp, body in reference["experiments"].items():
        out[exp] = (body["weight"], {m: (d["coefficient"], d["higher_is_better"]) for m, d in body["metrics"].items()})
    return out


def case_value(row: dict, metrics: dict) -> float:
    return sum(c * (row[m] if hib else -row[m]) for m, (c, hib) in metrics.items() if m in row)


def rank_entry(scores: dict, run: str, ref_scores: dict, cf: dict) -> dict:
    total, var, per_exp = 0.0, 0.0, {}
    for exp, (w, metrics) in cf.items():
        if exp not in scores["experiments"] or run not in scores["experiments"][exp]["results"]:
            continue
        agg = scores["experiments"][exp]["results"][run]
        ref = ref_scores["experiments"][exp]["results"][REF_RUN]
        contrib = sum(c * ((agg[m] - ref[m]) if hib else (ref[m] - agg[m])) for m, (c, hib) in metrics.items())
        failed = scores.get("status", {}).get(exp, {}).get(run, {}).get("failed", False)
        se = None
        if not failed:
            rows = {r["id"]: r for r in scores["per_case"][exp][run]}
            ref_rows = {r["id"]: r for r in ref_scores["per_case"][exp][REF_RUN]}
            diffs = [case_value(rows[i], metrics) - case_value(ref_rows[i], metrics) for i in ref_rows if i in rows]
            n = len(diffs)
            if n > 1:
                mean = sum(diffs) / n
                sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
                se = sd / math.sqrt(n)
                var += (w * se) ** 2
        per_exp[exp] = {"contribution": w * contrib, "paired_se": None if se is None else w * se, "failed": failed}
        total += w * contrib
    return {"rank": total, "paired_se": math.sqrt(var), "experiments": per_exp}


def main() -> None:
    reference = load(WORKSPACE / "scoring" / "reference.json")
    cf = coeffs(reference)
    cf = {e: v for e, v in cf.items() if e.startswith("procedural_")}
    ref_scores = load(WORKSPACE / "scoring" / "scores_test.json")
    entries = {}
    for run in ref_scores["experiments"]["procedural_reconstruction"]["results"]:
        entries[run] = rank_entry(ref_scores, run, ref_scores, cf)
    for path in sorted(NOTES.glob("*_test.json")):
        name = path.name[: -len("_test.json")]
        entries[name] = rank_entry(load(path), name, ref_scores, cf)
    width = max(len(n) for n in entries)
    for name, r in sorted(entries.items(), key=lambda kv: -kv[1]["rank"]):
        parts = " ".join(
            f"{e.split('_')[1][:6]}={v['contribution']:+.4f}{'F' if v['failed'] else ''}" for e, v in r["experiments"].items()
        )
        print(f"{name:{width}s} rank={r['rank']:+.4f} pairedSE={r['paired_se']:.4f}  {parts}")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main()
