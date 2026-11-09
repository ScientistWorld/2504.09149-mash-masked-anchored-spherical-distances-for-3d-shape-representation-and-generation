"""Rank every audited entry against the reference (pure Python; runs on the login node).

improvement_m = value - ref (higher is better) or ref - value (lower is better),
ref = the reference method ``mash`` in scoring/scores_test.json.

* raw rank        = sum_e weight_e * sum_m |coefficient_m| * improvement_m
* normalized rank = sum_e weight_e * sum_m |coefficient_m| * improvement_m / spread_{e,m}
  where spread_{e,m} is the standard deviation of metric m in experiment e
  across all non-failed audited entries (a stand-in for "how much the metric
  varies across the attempts ranked on this gym").

Paired standard errors use the per-case differences against the reference on
identical held-out inputs (raw scale; normalized scale uses the same spreads).
"""

from __future__ import annotations

import json
import math
import statistics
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
        if exp.startswith("_"):
            continue
        out[exp] = (body["weight"], {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in body["metrics"].items()})
    return out


def gather() -> dict[str, dict]:
    """name -> {"scores": score-file payload, "run": run key}."""

    entries = {}
    ref_scores = load(WORKSPACE / "scoring" / "scores_test.json")
    first = next(iter(ref_scores["experiments"].values()))
    for run in first["results"]:
        entries[run] = {"scores": ref_scores, "run": run}
    for path in sorted(NOTES.glob("*_test.json")):
        payload = load(path)
        exps = payload.get("experiments", {})
        if not exps:
            continue
        for run in next(iter(exps.values()))["results"]:
            entries[run] = {"scores": payload, "run": run}
    return entries


def main() -> None:
    reference = load(WORKSPACE / "scoring" / "reference.json")
    cf = coeffs(reference)
    entries = gather()
    ref = entries[REF_RUN]["scores"]

    def agg(name: str, exp: str) -> dict | None:
        e = entries[name]
        return e["scores"]["experiments"].get(exp, {}).get("results", {}).get(e["run"])

    def failed(name: str, exp: str) -> bool:
        e = entries[name]
        return bool(e["scores"].get("status", {}).get(exp, {}).get(e["run"], {}).get("failed", False))

    spreads = {}
    for exp, (_, metrics) in cf.items():
        for m in metrics:
            vals = [agg(n, exp)[m] for n in entries if agg(n, exp) is not None and not failed(n, exp)]
            spreads[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

    results = {}
    for name in entries:
        raw = norm = 0.0
        var_raw = var_norm = 0.0
        per_exp = {}
        for exp, (w, metrics) in cf.items():
            a = agg(name, exp)
            r = ref["experiments"][exp]["results"][REF_RUN]
            if a is None:
                continue
            c_raw = sum(c * ((a[m] - r[m]) if hib else (r[m] - a[m])) for m, (c, hib) in metrics.items())
            c_norm = sum(
                c * ((a[m] - r[m]) if hib else (r[m] - a[m])) / max(spreads[(exp, m)], 1e-12)
                for m, (c, hib) in metrics.items()
            )
            se_raw = se_norm = None
            if not failed(name, exp):
                rows = {x["id"]: x for x in entries[name]["scores"]["per_case"][exp][entries[name]["run"]]}
                ref_rows = {x["id"]: x for x in ref["per_case"][exp][REF_RUN]}
                ids = [i for i in ref_rows if i in rows]

                def case_val(row: dict, normed: bool) -> float:
                    return sum(
                        c * (row[m] if hib else -row[m]) / (max(spreads[(exp, m)], 1e-12) if normed else 1.0)
                        for m, (c, hib) in metrics.items()
                    )

                for normed in (False, True):
                    diffs = [case_val(rows[i], normed) - case_val(ref_rows[i], normed) for i in ids]
                    if len(diffs) > 1:
                        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
                        if normed:
                            se_norm = w * se
                            var_norm += se_norm**2
                        else:
                            se_raw = w * se
                            var_raw += se_raw**2
            per_exp[exp] = {
                "raw": w * c_raw,
                "normalized": w * c_norm,
                "paired_se_raw": se_raw,
                "paired_se_normalized": se_norm,
                "failed": failed(name, exp),
                "metrics": {m: a[m] for m in metrics},
            }
            raw += w * c_raw
            norm += w * c_norm
        results[name] = {
            "rank_raw": raw,
            "paired_se_raw": math.sqrt(var_raw),
            "rank_normalized": norm,
            "paired_se_normalized": math.sqrt(var_norm),
            "experiments": per_exp,
        }

    width = max(len(n) for n in results)
    print(f"{'entry':{width}s}   raw rank (SE)        normalized rank (SE)   per-experiment normalized")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["rank_normalized"]):
        parts = " ".join(
            f"{e.split('_')[1][:6]}={v['normalized']:+.3f}{'F' if v['failed'] else ''}" for e, v in r["experiments"].items()
        )
        print(
            f"{name:{width}s} {r['rank_raw']:+.5f} ({r['paired_se_raw']:.5f})  "
            f"{r['rank_normalized']:+8.3f} ({r['paired_se_normalized']:.3f})  {parts}"
        )
    out = {"spreads": {f"{e}:{m}": s for (e, m), s in spreads.items()}, "entries": results}
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
