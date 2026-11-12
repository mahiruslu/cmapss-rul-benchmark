"""Progress of the WP-4 hyperparameter search across all study databases.

Usage: uv run python tools/hpo_progress.py
"""

from pathlib import Path

import optuna

optuna.logging.set_verbosity(optuna.logging.ERROR)
DB = Path("results/hpo/db")
total = {"COMPLETE": 0, "PRUNED": 0, "FAIL": 0, "RUNNING": 0}
rows = []
for db in sorted(DB.glob("*.db")):
    name = db.stem
    st = optuna.load_study(study_name=name, storage=f"sqlite:///{db}")
    live = [t for t in st.trials if not t.user_attrs.get("stale")]
    c = {k: sum(t.state.name == k for t in live) for k in total}
    for k in total:
        total[k] += c[k]
    best = min((t.value for t in live if t.state.name == "COMPLETE"), default=float("nan"))
    rows.append((name, c, best))
for name, c, best in rows:
    done = c["COMPLETE"] + c["PRUNED"] + c["FAIL"]
    print(
        f"{name:20s} {done:3d}/50  complete={c['COMPLETE']:2d} pruned={c['PRUNED']:2d} "
        f"fail={c['FAIL']} running={c['RUNNING']}  best val RMSE={best:.2f}"
    )
finished = total["COMPLETE"] + total["PRUNED"] + total["FAIL"]
print(
    f"\nTOTAL {finished}/1400 finished ({100 * finished / 1400:.1f}%), studies started {len(rows)}/28,"
    f" {total}"
)
