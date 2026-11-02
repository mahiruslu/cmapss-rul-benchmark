"""WP-3: baseline training of all 7 architectures on all 4 subsets (default hyperparameters).

Usage: uv run python scripts/run_baseline_grid.py [--seed 0] [--models lstm cnn] [--subsets FD001]
Writes results/baseline/runs/*.json (per run, incl. per-engine predictions),
results/baseline/grid.csv (summary) and checkpoints/baseline/*.pt (gitignored).
Runs that already have a JSON are skipped, so the script can be resumed.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from rulbench.data import SUBSETS
from rulbench.experiment import load_data_config, prepare_subset, run
from rulbench.models import MODELS

ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
OUT = Path("results/baseline")  # overridden by --out


def summarize(out: Path = OUT) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    keep = [
        "model",
        "subset",
        "seed",
        "params",
        "best_epoch",
        "best_val_rmse",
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
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=ORDER)
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    ap.add_argument("--out", default="results/baseline_14feat")
    args = ap.parse_args()
    out = Path(args.out)
    ckpt = Path("checkpoints") / out.name
    assert set(args.models) <= set(MODELS)

    dcfg = load_data_config()
    for subset in args.subsets:
        data = prepare_subset(subset, dcfg)
        for m in args.models:
            if (out / "runs" / f"{m}_{subset}_s{args.seed}.json").exists():
                print(f"skip {m} {subset}")
                continue
            r = run(
                m, subset, args.seed, dcfg=dcfg, data=data, results_dir=out, checkpoint_dir=ckpt
            )
            print(
                f"{m:12s} {subset}  val={r['best_val_rmse']:.2f}  test={r['test_rmse']:.2f}"
                f"  clip={r['test_clipped_rmse']:.2f}  {r['train_time_s']:.0f}s",
                flush=True,
            )
    df = summarize(out)
    print(df.pivot(index="model", columns="subset", values="test_rmse").round(2))


if __name__ == "__main__":
    main()
