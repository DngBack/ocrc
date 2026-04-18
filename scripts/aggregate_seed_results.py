from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from oscrc.analysis.bootstrap_ci import bootstrap_ci_mean
from oscrc.metrics.selective_metrics import summarize_stream


def _base_experiment(name: str) -> str:
    return re.sub(r"_seed\d+$", "", name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate stream_log.csv across seeds: mean±std + bootstrap 95% CI.")
    ap.add_argument("--input_dir", type=str, default="outputs")
    ap.add_argument("--out_dir", type=str, default="outputs/_aggregated")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    root = Path(args.input_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(root.rglob("stream_log.csv")):
        exp = p.parent.parent.name
        method = p.parent.name
        df = pd.read_csv(p)
        summ = summarize_stream(df, alpha=args.alpha)
        summ["experiment"] = exp
        summ["base_experiment"] = _base_experiment(exp)
        summ["method"] = method
        summ["seed"] = int(m.group(1)) if (m := re.search(r"_seed(\d+)$", exp)) else -1
        rows.append(summ)

    if not rows:
        print("No stream_log.csv found.")
        return

    long = pd.DataFrame(rows)
    metrics = [
        "selective_risk",
        "acceptance_rate",
        "generalized_risk",
        "avg_set_size_accepted",
        "window_violation_rate",
        "augrc",
        "mean_recovery_delay",
        "alarm_rate",
    ]
    agg_rows = []
    for (base, method), g in long.groupby(["base_experiment", "method"]):
        r = {"base_experiment": base, "method": method, "n_seeds": int(len(g))}
        for m in metrics:
            vals = g[m].astype(float).to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                r[f"{m}_mean"] = np.nan
                r[f"{m}_std"] = np.nan
                r[f"{m}_ci_lo"] = np.nan
                r[f"{m}_ci_hi"] = np.nan
                continue
            mean, lo, hi = bootstrap_ci_mean(vals, n_boot=args.n_boot, seed=0)
            r[f"{m}_mean"] = mean
            r[f"{m}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            r[f"{m}_ci_lo"] = lo
            r[f"{m}_ci_hi"] = hi
        agg_rows.append(r)

    out_df = pd.DataFrame(agg_rows)
    outp = out / "aggregated_by_seed.csv"
    out_df.to_csv(outp, index=False)
    long.to_csv(out / "per_seed_metrics.csv", index=False)
    print(f"Wrote {outp}")


if __name__ == "__main__":
    main()
