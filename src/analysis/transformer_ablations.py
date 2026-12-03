"""Feature-family ablations for the FINAL model, Transformer + DeepSurv (5 games).

Same design as the Cox and DeepSurv ablations: refit on the training seasons with
one feature family removed, score the validation season (2022-23), and report the
drop in C-index against the full 5-game Transformer with a PAIRED 95% CI (both
models scored on the same bootstrap resamples of players). The test season is
not used. Each model is the seed ensemble (average standardized log-risk over
its seeds), exactly as in src.models.compare.

For the Transformer a family can appear twice: as tabular features and as
per-game inputs in the sequence. `tf5_no_<family>` removes both;
`tf5_no_workload_summary` removes only the tabular workload features (the raw
previous games are kept), repeating the earlier 20-game test on the final model.

Run first:  python -m src.models.neural --runs tf5_ablations
Usage:      python -m src.analysis.transformer_ablations
Writes:     data/processed/analysis/transformer_ablations.md and .csv
"""
import numpy as np
import pandas as pd

from src.config import PROCESSED
from src.models.baselines import _md
from src.models.compare import ensemble, load
from src.models.metrics import c_index, cluster_bootstrap

OUT = PROCESSED / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
FULL = "tf_len5"
ROWS = [("tf5_no_history", "Injury history"),
        ("tf5_no_workload", "Workload (summary features and raw games)"),
        ("tf5_no_workload_summary", "Workload summary features only (raw games kept)"),
        ("tf5_no_schedule", "Schedule (tabular and per-game)"),
        ("tf5_no_travel", "Travel (tabular and per-game)"),
        ("tf5_no_bio", "Player characteristics")]


def ablate(df):
    t, e, pid = df.time.to_numpy(), df.event.to_numpy(), df.PLAYER_ID.to_numpy()
    full, cols = ensemble(df, FULL)
    if full is None:
        raise SystemExit(f"no {FULL} predictions - run python -m src.models.neural --runs tf_len5")
    c_full = c_index(t, e, full)
    out = []
    for run, label in ROWS:
        alt, alt_cols = ensemble(df, run)
        if alt is None:
            print(f"skipping {run}: no predictions (run python -m src.models.neural --runs tf5_ablations)")
            continue
        lo, hi = cluster_bootstrap(lambda i: c_index(t[i], e[i], full[i]) - c_index(t[i], e[i], alt[i]), pid)
        c_alt = c_index(t, e, alt)
        out.append({"removed": label, "run": run, "seeds": len(alt_cols), "c_full": c_full, "c_without": c_alt,
                    "c_drop": c_full - c_alt, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out), len(cols)


def main():
    df = load()
    tab, n_full = ablate(df)
    if tab.empty:
        raise SystemExit("nothing to report")
    tab.to_csv(OUT / "transformer_ablations.csv", index=False)
    md = ["# Feature-family ablations: Transformer + DeepSurv (5 games), validation season 2022-23\n",
          f"Full model ({FULL}, {n_full}-seed ensemble) C-index: **{tab.c_full.iloc[0]:.3f}**. Each row refits the "
          "model without one family (same seeds, settings and training seasons). `c_drop` > 0 means the family "
          "helps; the paired 95% CI comes from scoring both models on the same 200 bootstrap resamples of players. "
          "A CI that excludes 0 is a reliable contribution. The test season was not used.\n",
          _md(tab.drop(columns=["c_full"])), ""]
    (OUT / "transformer_ablations.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"saved {OUT / 'transformer_ablations.md'}")


if __name__ == "__main__":
    main()
