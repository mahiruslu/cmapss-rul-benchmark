"""WP-4 final training: best HPO configuration x 3 seeds, tested once.

Usage: uv run python scripts/run_final.py [--protocol es|retrain] [--seeds 0 1 2]
  es (main): training engines + early stopping on the fixed validation engines -> results/final
  retrain (ablation A6, proposal wording): train+val, fixed best_epoch -> results/final_retrain
Outputs: results/final/runs/*.json (incl. per-engine test predictions), results/final/grid.csv,
results/final/summary.csv (mean ± std over seeds), checkpoints/final/*.pt, MLflow "final".
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from rulbench.experiment import load_data_config, prepare_subset
from rulbench.hpo import FINAL_DIR, FINAL_SEEDS, HPO_DIR, final_run, prepare_full

ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def summarize(out: Path = FINAL_DIR) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    keep = [
        "model",
        "subset",
        "seed",
        "params",
        "epochs",
        "test_rmse",
        "test_mae",
        "test_r2",
        "test_score",
        "test_score_mean",
        "test_clipped_rmse",
        "test_clipped_score",
        "train_time_s",
        "latency_ms_cpu_b1",
        "device",
        "git",
    ]
    df = pd.DataFrame(rows)[keep]
    df["model"] = pd.Categorical(df["model"], ORDER, ordered=True)
    df = df.sort_values(["subset", "model", "seed"])
    df.to_csv(out / "grid.csv", index=False, float_format="%.4f")
    metrics = [
        "test_rmse",
        "test_mae",
        "test_r2",
        "test_score",
        "test_clipped_rmse",
        "train_time_s",
        "latency_ms_cpu_b1",
    ]
    agg = df.groupby(["subset", "model"], observed=True)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.join(df.groupby(["subset", "model"], observed=True)[["params", "epochs"]].first())
    agg.reset_index().to_csv(out / "summary.csv", index=False, float_format="%.4f")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["es", "retrain"], default="es")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(FINAL_SEEDS))
    ap.add_argument("--models", nargs="*", default=ORDER)
    ap.add_argument("--subsets", nargs="*", default=SUBSETS)
    args = ap.parse_args()
    dcfg = load_data_config()
    out = FINAL_DIR if args.protocol == "es" else Path("results/final_retrain")
    ckpt = Path("checkpoints") / out.name
    for s in args.subsets:
        data = prepare_subset(s, dcfg) if args.protocol == "es" else prepare_full(s, dcfg)
        for m in args.models:
            best_path = HPO_DIR / "best" / f"{m}_{s}.json"
            if not best_path.exists():
                print(f"no HPO result for {m} {s}, skipped")
                continue
            best = json.loads(best_path.read_text())
            for seed in args.seeds:
                if (out / "runs" / f"{m}_{s}_s{seed}.json").exists():
                    continue
                r = final_run(
                    m, s, seed, best, data, dcfg, out=out, ckpt=ckpt, protocol=args.protocol
                )
                print(
                    f"{m:12s} {s} seed={seed}  test RMSE {r['test_rmse']:.2f}  "
                    f"Score {r['test_score']:.0f}  ({r['epochs']} ep, {r['train_time_s']:.0f}s)",
                    flush=True,
                )
    df = summarize(out)
    print(df.groupby(["model", "subset"], observed=True)["test_rmse"].mean().unstack().round(2))


if __name__ == "__main__":
    main()
