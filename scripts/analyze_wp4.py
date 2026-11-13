"""WP-4 summary: HPO statistics, best configurations, final-run result matrix and figures.

Usage: uv run python scripts/analyze_wp4.py
Writes results/hpo/summary.csv, results/final/matrix_*.csv and results/figures/wp4/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HPO = Path("results/hpo")
FINAL = Path("results/final")
FIG = Path("results/figures/wp4")
ORDER = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
NAMES = {
    "cnn": "CNN",
    "lstm": "LSTM",
    "bilstm": "Bi-LSTM",
    "gru": "GRU",
    "tcn": "TCN",
    "cnn_lstm": "CNN-LSTM",
    "transformer": "Transformer",
}
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e6e5e0", "#b9b8b0"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  figure:", FIG / f"{name}.png")


def hpo_summary() -> pd.DataFrame:
    rows = []
    for m in ORDER:
        for s in SUBSETS:
            tp = HPO / "trials" / f"{m}_{s}.csv"
            bp = HPO / "best" / f"{m}_{s}.json"
            if not tp.exists():
                continue
            t = pd.read_csv(tp)
            b = json.loads(bp.read_text()) if bp.exists() else {}
            rows.append(
                {
                    "model": m,
                    "subset": s,
                    "n_trials": len(t),
                    "complete": int((t.state == "COMPLETE").sum()),
                    "pruned": int((t.state == "PRUNED").sum()),
                    "fail": int((t.state == "FAIL").sum()),
                    "hpo_hours": t.get("user_attrs_train_time_s", pd.Series(dtype=float)).sum()
                    / 3600,
                    "best_val_rmse": b.get("best_val_rmse"),
                    "best_epoch": b.get("best_epoch"),
                    "params_count": b.get("params_count"),
                    "best_params": json.dumps(b.get("params", {}), ensure_ascii=False),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(HPO / "summary.csv", index=False, float_format="%.4f")
    return df


def fig_convergence():
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=False)
    for ax, s in zip(axes, SUBSETS, strict=True):
        tails, heads = [], []
        for k, m in enumerate(ORDER):
            tp = HPO / "trials" / f"{m}_{s}.csv"
            if not tp.exists():
                continue
            t = pd.read_csv(tp).sort_values("number").reset_index(drop=True)
            t = t[t["state"].isin(["COMPLETE", "PRUNED"])].reset_index(drop=True)  # drop stale
            v = t["value"].where(t["state"] == "COMPLETE")
            best = v.cummin().ffill()  # pruned trials carry the running best forward
            ax.plot(np.arange(len(best)), best, color=CAT[k], lw=1.6, label=NAMES[m])
            tails.append(best.iloc[5:].max())
            heads.append(best.min())
        ax.set_ylim(min(heads) - 0.3, max(tails) + 0.6)  # first trials (e.g. TCN ~30) off-scale
        ax.set_title(s)
        ax.set_xlabel("Deneme")
    axes[0].set_ylabel("En iyi validation RMSE")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.tight_layout()
    save(fig, "sekil_hpo_yakinsama")


def final_matrices() -> pd.DataFrame | None:
    gp = FINAL / "grid.csv"
    if not gp.exists():
        return None
    g = pd.read_csv(gp)
    for metric in ("test_rmse", "test_score", "test_clipped_rmse", "test_mae", "test_r2"):
        mean = g.pivot_table(index="model", columns="subset", values=metric, aggfunc="mean")
        std = g.pivot_table(index="model", columns="subset", values=metric, aggfunc="std")
        mean = mean.reindex(ORDER)[SUBSETS]
        std = std.reindex(ORDER)[SUBSETS]
        out = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
        out.to_csv(FINAL / f"matrix_{metric}.csv")
    return g


def fig_final(g: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=False)
    for ax, s in zip(axes, SUBSETS, strict=True):
        sub = g[g.subset == s].groupby("model")["test_rmse"].agg(["mean", "std"]).reindex(ORDER)
        x = np.arange(len(ORDER))
        # dots + error bars: the axis does not start at zero, so bars would exaggerate differences
        for i, m in enumerate(ORDER):
            ax.errorbar(
                x[i],
                sub.loc[m, "mean"],
                yerr=sub.loc[m, "std"],
                fmt="o",
                ms=7,
                color=CAT[i],
                ecolor=INK2,
                elinewidth=0.9,
                capsize=3,
                markeredgecolor="white",
                markeredgewidth=1,
            )
        ax.set_xticks(x, [NAMES[m] for m in ORDER], rotation=60, ha="right", fontsize=8)
        ax.set_title(s)
        lo, hi = (sub["mean"] - sub["std"]).min(), (sub["mean"] + sub["std"]).max()
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test RMSE (ortalama ± std, 3 tohum)")
    fig.tight_layout()
    fig.text(
        0.5,
        -0.03,
        "Not: y eksenleri sıfırdan başlamaz; ölçekler alt kümeler arasında farklıdır.",
        ha="center",
        fontsize=8,
        color=INK2,
    )
    save(fig, "sekil_nihai_test_rmse")


def fig_cost(g: pd.DataFrame):
    agg = (
        g.groupby("model")
        .agg(
            params=("params", "mean"), lat=("latency_ms_cpu_b1", "mean"), rmse=("test_rmse", "mean")
        )
        .reindex(ORDER)
    )
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for k, m in enumerate(ORDER):
        ax.scatter(
            agg.loc[m, "lat"],
            agg.loc[m, "rmse"],
            s=60,
            color=CAT[k],
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
        ax.annotate(
            NAMES[m],
            (agg.loc[m, "lat"], agg.loc[m, "rmse"]),
            xytext=(6, -11) if m == "transformer" else (6, 4),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
    ax.set_xlabel("CPU çıkarım gecikmesi (ms, batch = 1)")
    ax.set_ylabel("Ortalama test RMSE (4 alt veri seti)")
    save(fig, "sekil_dogruluk_maliyet")


def protocol_comparison():
    a, b = FINAL / "grid.csv", Path("results/final_retrain/grid.csv")
    if not (a.exists() and b.exists()):
        return
    es = pd.read_csv(a).groupby(["model", "subset"])["test_rmse"].mean().rename("es")
    rt = pd.read_csv(b).groupby(["model", "subset"])["test_rmse"].mean().rename("retrain")
    df = pd.concat([es, rt], axis=1).dropna()
    df["retrain_minus_es"] = df.retrain - df.es
    df.to_csv(FINAL / "protocol_comparison.csv", float_format="%.4f")
    print(
        f"A6: ES better in {(df.retrain_minus_es > 0).sum()}/{len(df)}, "
        f"mean diff {df.retrain_minus_es.mean():.2f}"
    )


def main():
    s = hpo_summary()
    if not s.empty:
        print(
            s[
                [
                    "model",
                    "subset",
                    "complete",
                    "pruned",
                    "fail",
                    "best_val_rmse",
                    "best_epoch",
                    "hpo_hours",
                ]
            ].to_string(index=False)
        )
        print("total HPO compute hours:", round(s.hpo_hours.sum(), 2))
        fig_convergence()
    g = final_matrices()
    if g is not None:
        fig_final(g)
        fig_cost(g)
        print(pd.read_csv(FINAL / "matrix_test_rmse.csv").to_string(index=False))
        protocol_comparison()


if __name__ == "__main__":
    main()
