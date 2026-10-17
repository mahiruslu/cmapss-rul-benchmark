"""WP-2: exploratory data analysis of C-MAPSS FD001-FD004.

Usage: uv run python scripts/eda.py
Writes thesis-ready figures to results/figures/eda/ (PNG, 300 dpi) and the numbers behind
them to results/eda/summary.json. Figure labels are in Turkish (thesis language).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from rulbench.data import (
    ALL_SENSORS,
    DROPPED_SENSORS,
    N_CONDITIONS,
    SENSORS,
    SETTINGS,
    SUBSETS,
    ConditionNormalizer,
    add_test_rul,
    add_train_rul,
    load_subset,
)

FIG = Path("results/figures/eda")
OUT = Path("results/eda")

# Validated categorical palette (light surface), fixed order; text never in series color.
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e6e5e0", "#b9b8b0"
DIVERGING = LinearSegmentedColormap.from_list("bwr_soft", ["#2a78d6", "#f0efec", "#e34948"])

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

SENSOR_TR = {  # Saxena et al. (2008), Table 2 — Turkish descriptions for figure titles
    "s2": "LPC çıkış sıcaklığı (T24)",
    "s3": "HPC çıkış sıcaklığı (T30)",
    "s4": "LPT çıkış sıcaklığı (T50)",
    "s7": "HPC çıkış toplam basıncı (P30)",
    "s9": "Fiziksel çekirdek hızı (Nc)",
    "s11": "HPC çıkış statik basıncı (Ps30)",
    "s12": "Yakıt akışı / Ps30 oranı (phi)",
    "s14": "Düzeltilmiş çekirdek hızı (NRc)",
    "s15": "Baypas oranı (BPR)",
    "s17": "Sızma entalpisi (htBleed)",
    "s20": "HPT soğutucu sızıntısı (W31)",
    "s21": "LPT soğutucu sızıntısı (W32)",
}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  figure:", FIG / f"{name}.png")


def subset_table(raws) -> list[dict]:
    rows = []
    for name, raw in raws.items():
        tl = raw.train.groupby("unit")["cycle"].max()
        te = raw.test.groupby("unit")["cycle"].max()
        rows.append(
            {
                "subset": name,
                "conditions": N_CONDITIONS[name],
                "fault_modes": 1 if name in ("FD001", "FD002") else 2,
                "train_units": int(raw.train["unit"].nunique()),
                "test_units": int(raw.test["unit"].nunique()),
                "train_rows": len(raw.train),
                "test_rows": len(raw.test),
                "train_len_min": int(tl.min()),
                "train_len_mean": round(float(tl.mean()), 1),
                "train_len_max": int(tl.max()),
                "test_len_min": int(te.min()),
                "test_len_mean": round(float(te.mean()), 1),
                "test_len_max": int(te.max()),
                "test_lt_30": int((te < 30).sum()),
                "test_lt_50": int((te < 50).sum()),
                "test_rul_min": int(raw.test_rul.min()),
                "test_rul_mean": round(float(raw.test_rul.mean()), 1),
                "test_rul_max": int(raw.test_rul.max()),
                "test_rul_gt_125": int((raw.test_rul > 125).sum()),
            }
        )
    return rows


def fig_lifetimes(raws) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharey="row")
    for j, (name, raw) in enumerate(raws.items()):
        tl = raw.train.groupby("unit")["cycle"].max()
        te = raw.test.groupby("unit")["cycle"].max()
        bins = np.arange(0, 560, 20)
        axes[0, j].hist(tl, bins=bins, color=CAT[0], edgecolor="white", linewidth=0.8)
        axes[0, j].set_title(f"{name}")
        axes[1, j].hist(te, bins=bins, color=CAT[1], edgecolor="white", linewidth=0.8)
        for w, ls in ((30, "-"), (50, "--")):
            axes[1, j].axvline(w, color=INK, lw=1, ls=ls)
        axes[1, j].set_xlabel("Gözlenen çevrim sayısı")
    axes[0, 0].set_ylabel("Eğitim motoru\n(arızaya kadar ömür)")
    axes[1, 0].set_ylabel("Test motoru\n(kesik gözlem uzunluğu)")
    axes[1, 3].text(30, axes[1, 3].get_ylim()[1] * 0.9, " W=30", color=INK, fontsize=8)
    axes[1, 3].text(50, axes[1, 3].get_ylim()[1] * 0.75, " W=50", color=INK, fontsize=8)
    fig.tight_layout()
    save(fig, "sekil_omur_dagilimi")


def fig_test_rul(raws) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    for j, (name, raw) in enumerate(raws.items()):
        axes[j].hist(
            raw.test_rul, bins=np.arange(0, 220, 10), color=CAT[0], edgecolor="white", linewidth=0.8
        )
        axes[j].axvline(125, color=INK, lw=1, ls="--")
        share = (raw.test_rul > 125).mean() * 100
        axes[j].set_title(f"{name}  (RUL > 125: %{share:.0f})")
        axes[j].set_xlabel("Gerçek test RUL (çevrim)")
    axes[0].set_ylabel("Motor sayısı")
    fig.tight_layout()
    save(fig, "sekil_test_rul_dagilimi")


def fig_rul_label() -> None:
    T = 220
    t = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.plot(t, T - t, color=MUTED, lw=1.5, ls="--", label="Doğrusal RUL = T − t")
    ax.plot(
        t,
        np.minimum(T - t, 125),
        color=CAT[0],
        lw=2,
        label="Parçalı-doğrusal RUL (RUL$_{early}$ = 125)",
    )
    ax.axhline(125, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("Çevrim (t)")
    ax.set_ylabel("RUL etiketi (çevrim)")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "sekil_rul_etiketleme")


def fig_sensor_trends(raw) -> dict:
    df = add_train_rul(raw.train, None)
    show = ["s2", "s3", "s4", "s7", "s11", "s12", "s15", "s21"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.8))
    slopes = {}
    for ax, s in zip(axes.ravel(), show, strict=True):
        for _, g in df.groupby("unit"):
            ax.plot(-g["rul"], g[s], color=MUTED, lw=0.3, alpha=0.5)
        trend = df.groupby("rul")[s].mean().sort_index()
        trend = trend[trend.index <= 300]
        ax.plot(-trend.index, trend.to_numpy(), color=CAT[0], lw=2)
        ax.set_title(SENSOR_TR[s], fontsize=8.5)
        ax.set_xlabel("Arızaya kalan çevrim (−RUL)", fontsize=8)
        ax.set_xlim(-300, 0)
        corr = float(np.corrcoef(df[s], df["rul"])[0, 1])
        slopes[s] = round(corr, 3)
    fig.tight_layout()
    save(fig, "sekil_sensor_egilimleri_FD001")
    return slopes


def fig_correlation(raw) -> dict:
    df = add_train_rul(raw.train, 125)
    cols = [*SENSORS, "rul"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    labels = [c if c != "rul" else "RUL" for c in cols]
    ax.set_xticks(range(len(cols)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)), labels, fontsize=8)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.1f}".replace("0.", ".").replace("-.", "−."),
                ha="center",
                va="center",
                fontsize=5.5,
                color="white" if abs(v) > 0.7 else INK,
            )
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Pearson korelasyonu")
    save(fig, "sekil_korelasyon_FD001")
    return {s: round(float(corr.loc[s, "rul"]), 3) for s in SENSORS}


def fig_conditions(raw) -> dict:
    norm = ConditionNormalizer(6, SENSORS, seed=0).fit(raw.train)
    cond = norm.conditions(raw.train)
    centers = norm.kmeans.cluster_centers_
    order = np.argsort(centers[:, 0])  # stable colour order: by altitude
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    counts = {}
    for k, c in enumerate(order):
        m = cond == c
        ax.scatter(
            raw.train.loc[m, "os1"],
            raw.train.loc[m, "os2"],
            s=12,
            color=CAT[k],
            edgecolor="white",
            linewidth=0.3,
            label=f"Koşul {k + 1}",
        )
        cx, cy = centers[c, 0], centers[c, 1]
        ax.annotate(
            f"K{k + 1}", (cx, cy), xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK
        )
        counts[f"K{k + 1}"] = {
            "n": int(m.sum()),
            "os1": round(float(cx), 2),
            "os2": round(float(cy), 3),
            "os3": round(float(centers[c, 2]), 1),
        }
    ax.set_xlabel("Ayar 1 (irtifa, ×1000 ft)")
    ax.set_ylabel("Ayar 2 (Mach)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    save(fig, "sekil_calisma_kosullari_FD002")
    return counts


def fig_condition_norm(raw) -> dict:
    df = add_train_rul(raw.train, None)
    unit = int(df.groupby("unit")["cycle"].max().idxmax())
    g = df[df["unit"] == unit]
    s = "s2"
    glob = ConditionNormalizer(1, SENSORS).fit(df).transform(g)
    cnd = ConditionNormalizer(6, SENSORS, seed=0).fit(df).transform(g)
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharex=True)
    axes[0].plot(g["cycle"], glob[s], color=CAT[1], lw=0.8)
    axes[0].set_title("Küresel Z-skor (koşul etkisi baskın)")
    axes[1].plot(g["cycle"], cnd[s], color=CAT[0], lw=0.8)
    z = np.polyfit(g["cycle"], cnd[s], 1)
    axes[1].plot(g["cycle"], np.polyval(z, g["cycle"]), color=INK, lw=1.2, ls="--")
    axes[1].set_title("Koşula göre Z-skor (bozulma eğilimi görünür)")
    for ax in axes:
        ax.set_xlabel("Çevrim")
    axes[0].set_ylabel(f"{SENSOR_TR[s]}\n(normalize)")
    fig.tight_layout()
    save(fig, "sekil_kosula_gore_normalizasyon_FD002")
    rho = lambda x: float(np.corrcoef(g["cycle"], x)[0, 1])  # noqa: E731
    return {
        "unit": unit,
        "sensor": s,
        "corr_cycle_global": round(rho(glob[s]), 3),
        "corr_cycle_condition": round(rho(cnd[s]), 3),
    }


def fig_correlation_all(raws) -> dict:
    """Sensor-RUL correlation, all subsets (FD002/FD004 after condition-wise normalization)."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    out = {}
    for ax, (name, raw) in zip(axes, raws.items(), strict=True):
        df = add_train_rul(raw.train, 125)
        if N_CONDITIONS[name] > 1:
            df = ConditionNormalizer(N_CONDITIONS[name], SENSORS, seed=0).fit(df).transform(df)
        corr = df[SENSORS].corrwith(df["rul"])
        out[name] = {s: round(float(v), 3) for s, v in corr.items()}
        y = np.arange(len(SENSORS))
        colors = [DIVERGING(0.5 + v / 2) for v in corr.to_numpy()]
        ax.barh(y, corr.to_numpy(), color=colors, edgecolor=MUTED, linewidth=0.4)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(-1, 1)
        ax.set_title(name + (" (koşula göre norm.)" if N_CONDITIONS[name] > 1 else ""), fontsize=9)
        ax.set_xlabel("RUL ile korelasyon")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(SENSORS)), SENSORS, fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "sekil_korelasyon_tum_altkumeler")
    return out


def conditions_table(raws) -> dict:
    out = {}
    for name in ("FD002", "FD004"):
        raw = raws[name]
        norm = ConditionNormalizer(6, SENSORS, seed=0).fit(raw.train)
        c_tr, c_te = norm.conditions(raw.train), norm.conditions(raw.test)
        out[name] = {
            "train_counts": np.bincount(c_tr, minlength=6).tolist(),
            "test_counts": np.bincount(c_te, minlength=6).tolist(),
            "centers": np.round(norm.kmeans.cluster_centers_, 3).tolist(),
        }
    return out


def fault_mode_direction(raws) -> dict:
    """Share of training engines whose sensor rises over the last 100 cycles before failure.

    One fault mode -> every engine moves the same way (share 0 or 1); two fault modes (FD003/FD004)
    split some sensors into opposite directions.
    """
    out = {}
    for name in ("FD001", "FD003"):
        df = add_train_rul(raws[name].train, None)
        res = {}
        for s in SENSORS:
            slopes = [
                np.polyfit(-g["rul"], g[s], 1)[0] for _, g in df[df["rul"] <= 100].groupby("unit")
            ]
            res[s] = round(float(np.mean(np.array(slopes) > 0)), 2)
        out[name] = res
    return out


def sensor_variance(raws) -> dict:
    out = {}
    for name, raw in raws.items():
        g_std = raw.train[ALL_SENSORS].std()
        if N_CONDITIONS[name] > 1:
            norm = ConditionNormalizer(6, SENSORS, seed=0).fit(raw.train)
            c = norm.conditions(raw.train)
            w_std = raw.train.assign(c=c).groupby("c")[ALL_SENSORS].std().max()
        else:
            w_std = g_std
        out[name] = {
            s: {
                "global_std": round(float(g_std[s]), 4),
                "max_within_condition_std": round(float(w_std[s]), 4),
            }
            for s in DROPPED_SENSORS
        }
    return out


def main() -> None:
    raws = {n: load_subset(n) for n in SUBSETS}
    summary = {"subsets": subset_table(raws)}
    fig_lifetimes(raws)
    fig_test_rul(raws)
    fig_rul_label()
    summary["fd001_sensor_rul_corr_unclipped"] = fig_sensor_trends(raws["FD001"])
    summary["fd001_sensor_rul_corr_clipped125"] = fig_correlation(raws["FD001"])
    summary["fd002_conditions"] = fig_conditions(raws["FD002"])
    summary["fd002_condition_norm_example"] = fig_condition_norm(raws["FD002"])
    summary["dropped_sensor_variance"] = sensor_variance(raws)
    summary["sensor_rul_corr_all"] = fig_correlation_all(raws)
    summary["conditions_fd002_fd004"] = conditions_table(raws)
    summary["rising_share_last100"] = fault_mode_direction(raws)
    test_rul = {n: add_test_rul(r.test, r.test_rul, None)["rul"].max() for n, r in raws.items()}
    summary["test_rul_max_any_cycle"] = {k: float(v) for k, v in test_rul.items()}
    summary["settings_columns"] = SETTINGS
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(pd.DataFrame(summary["subsets"]).set_index("subset").T.to_string())


if __name__ == "__main__":
    main()
