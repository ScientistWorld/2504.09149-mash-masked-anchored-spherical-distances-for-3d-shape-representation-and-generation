"""Rank every audited entry against the reference (pure Python; runs on the login node).

improvement_m = value - ref (higher is better) or ref - value (lower is better),
ref = the reference method ``mash`` in scoring/scores_test.json.

* normalized rank = sum_e weight_e * sum_m |coefficient_m| * improvement_m / spread_{e,m}
  where spread_{e,m} is the standard deviation of metric m in experiment e
  across the non-failed *reconstruction attempts*: the reference, its seeds and
  reruns, the MASH variants and the disk-splat baseline.  Shortcut entries and
  the do-nothing copied-input baseline are excluded so that degenerate outputs
  do not set the scale (copied input inflates the Chamfer/F spreads ~15x but
  not the Hausdorff spread).  This stands in for "how much the metric varies
  across the attempts ranked on this gym".  The same ranks with copied input
  in the pool are reported as a sensitivity check ("full_pool").
* raw rank        = the same without dividing by the spread (unit-dependent).

Paired standard errors use the per-case differences against the reference on
identical held-out inputs.  Seed noise = SD of the normalized rank across the
reference seeds (mash, mash_seed11, mash_seed23).  The ordering is also
recomputed under alternative coefficient sets to check robustness.

Usage: python3 scripts/hardening/analyze.py [out.json]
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
SEEDS = ("mash", "mash_seed11", "mash_seed23")
NOT_ATTEMPTS = ("input_points",)  # do-nothing baseline: scored, but not part of the spread pool
ALT_COEFFS = {
    "chamfer_only": {"chamfer_l1": 1.0, "chamfer_l2": 0.5},
    "fscore_only": {"fscore": 1.0},
    "equal": {"chamfer_l1": 1.0, "chamfer_l2": 1.0, "fscore": 1.0, "precision": 1.0, "recall": 1.0, "hausdorff": 1.0},
    "no_hausdorff": {"chamfer_l1": 1.0, "chamfer_l2": 0.5, "fscore": 1.0, "precision": 0.5, "recall": 0.25},
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def coeffs(reference: dict) -> dict:
    out = {}
    for exp, body in reference["experiments"].items():
        if exp.startswith("_"):
            continue
        out[exp] = (body["weight"], {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in body["metrics"].items()})
    return out


def gather(slice_name: str) -> dict[str, dict]:
    """name -> {"scores": score-file payload, "run": run key}."""

    entries = {}
    ref_path = WORKSPACE / "scoring" / f"scores_{slice_name}.json"
    if ref_path.is_file():
        ref_scores = load(ref_path)
        for exp in ref_scores.get("experiments", {}).values():
            for run in exp["results"]:
                entries[run] = {"scores": ref_scores, "run": run}
    for path in sorted(NOTES.glob(f"*_{slice_name}.json")):
        payload = load(path)
        for exp in payload.get("experiments", {}).values():
            for run in exp["results"]:
                entries[run] = {"scores": payload, "run": run}
    return entries


def analyze(slice_name: str, cf: dict, full_pool: bool = False) -> dict:
    entries = gather(slice_name)
    if REF_RUN not in entries:
        return {}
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
            vals = [
                agg(n, exp)[m]
                for n in entries
                if not n.startswith("shortcut_") and agg(n, exp) is not None and not failed(n, exp)
                and (full_pool or n not in NOT_ATTEMPTS)
            ]
            spreads[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

    def rank(name: str, coeff_override: dict | None = None) -> dict:
        raw = norm = var_norm = 0.0
        per_exp = {}
        for exp, (w, metrics) in cf.items():
            if coeff_override is not None:
                metrics = {m: (coeff_override[m], metrics[m][1]) for m in metrics if m in coeff_override}
            a = agg(name, exp)
            if a is None or exp not in ref["experiments"]:
                continue
            r = ref["experiments"][exp]["results"][REF_RUN]
            imp = {m: ((a[m] - r[m]) if hib else (r[m] - a[m])) for m, (c, hib) in metrics.items()}
            c_raw = sum(c * imp[m] for m, (c, _) in metrics.items())
            c_norm = sum(c * imp[m] / max(spreads[(exp, m)], 1e-12) for m, (c, _) in metrics.items())
            se_norm = None
            if not failed(name, exp) and name != REF_RUN:
                rows = {x["id"]: x for x in entries[name]["scores"]["per_case"][exp][entries[name]["run"]]}
                ref_rows = {x["id"]: x for x in ref["per_case"][exp][REF_RUN]}
                ids = [i for i in ref_rows if i in rows]

                def case_val(row: dict) -> float:
                    return sum(
                        c * (row[m] if hib else -row[m]) / max(spreads[(exp, m)], 1e-12)
                        for m, (c, hib) in metrics.items()
                    )

                diffs = [case_val(rows[i]) - case_val(ref_rows[i]) for i in ids]
                if len(diffs) > 1:
                    se_norm = w * statistics.stdev(diffs) / math.sqrt(len(diffs))
                    var_norm += se_norm**2
            per_exp[exp] = {
                "raw": w * c_raw,
                "normalized": w * c_norm,
                "paired_se_normalized": se_norm,
                "failed": failed(name, exp),
                "metrics": {m: a[m] for m in a},
                "improvement": imp,
            }
            raw += w * c_raw
            norm += w * c_norm
        return {
            "rank_raw": raw,
            "rank_normalized": norm,
            "paired_se_normalized": math.sqrt(var_norm),
            "experiments": per_exp,
        }

    results = {name: rank(name) for name in entries}
    seed_ranks = [results[s]["rank_normalized"] for s in SEEDS if s in results]
    seed_sd = statistics.stdev(seed_ranks) if len(seed_ranks) > 1 else None
    alt = {}
    for label, override in ALT_COEFFS.items():
        alt[label] = {name: rank(name, override)["rank_normalized"] for name in entries}
    return {
        "spreads": {f"{e}:{m}": s for (e, m), s in spreads.items()},
        "seed_ranks": dict(zip([s for s in SEEDS if s in results], seed_ranks)),
        "seed_sd": seed_sd,
        "entries": results,
        "alternative_coefficients": alt,
    }


def short(exp: str) -> str:
    return exp.replace("procedural_", "").replace("_reconstruction", "") or "core"


def report(slice_name: str, out: dict) -> None:
    if not out:
        print(f"[{slice_name}] no reference scores")
        return
    results = out["entries"]
    width = max(len(n) for n in results)
    sd = out["seed_sd"]
    print(f"\n[{slice_name}] seed ranks {out['seed_ranks']}  seed SD {sd}")
    print(f"{'entry':{width}s}  normalized (paired SE)   raw        per-experiment normalized (F = failed)")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["rank_normalized"]):
        parts = " ".join(
            f"{short(e) or 'core'}={v['normalized']:+.3f}{'F' if v['failed'] else ''}" for e, v in r["experiments"].items()
        )
        se = r["paired_se_normalized"]
        zs = f" z={r['rank_normalized'] / se:+.1f}" if se else ""
        print(f"{name:{width}s} {r['rank_normalized']:+9.3f} ({se:.3f}){zs:9s} {r['rank_raw']:+9.4f}  {parts}")
    print("ordering under alternative coefficients:")
    for label, ranks in out["alternative_coefficients"].items():
        order = [n for n, _ in sorted(ranks.items(), key=lambda kv: -kv[1]) if not n.startswith("shortcut_")]
        print(f"  {label:14s} " + " > ".join(order))


def main() -> None:
    reference = load(WORKSPACE / "scoring" / "reference.json")
    cf = coeffs(reference)
    payload = {}
    for slice_name in ("test", "train"):
        payload[slice_name] = analyze(slice_name, cf)
        report(slice_name, payload[slice_name])
    payload["test_full_pool"] = analyze("test", cf, full_pool=True)
    report("test, copied input in the spread pool", payload["test_full_pool"])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
