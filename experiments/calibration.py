"""Reliability (calibration) plots from saved test predictions. OWNER: Vaibhav.

Reads results/preds/{split}_{model}_seed{seed}_mask{rate}.csv (columns y, p) for clean test
data (mask 0.0). For each split and model, predictions from all seeds are pooled, and
sklearn.calibration.calibration_curve bins them (10 equal-width bins).

Writes:
  results/figures/calibration.png    one panel per split, one line per model, diagonal = perfect
  results/calibration/calibration.csv  per split/model: actual positive rate, mean predicted
                                       probability, ratio, Brier, ECE (mean ± std over seeds)
  results/calibration/calibration.md   same table, for the report

Under the chronological split the test positive rate (38%) is ~7x the train rate (6%), so
models trained on train will underpredict: that is prevalence shift, not only a bad model.

Usage: python -m experiments.calibration [--mask 0.0] [--bins 10]
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "preds"
MODEL_ORDER = ["logreg", "xgb", "mlp", "ftt"]
MODEL_NAMES = {"logreg": "LogReg", "xgb": "XGBoost", "mlp": "MLP", "ftt": "FT-Transformer"}
SPLIT_ORDER = ["random", "chronological"]
PATTERN = re.compile(r"(?P<split>[a-z]+)_(?P<model>[a-z_]+)_seed(?P<seed>\d+)_mask(?P<mask>[\d.]+)\.csv")


def ece(y, p, bins):
    """Expected calibration error: bin-size-weighted |actual rate - mean prediction|."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return total


def load_preds(mask):
    runs = []
    for f in sorted(PREDS.glob("*.csv")):
        m = PATTERN.fullmatch(f.name)
        if m and float(m["mask"]) == mask:
            d = pd.read_csv(f)
            runs.append({"split": m["split"], "model": m["model"], "seed": int(m["seed"]),
                         "y": d["y"].to_numpy(), "p": d["p"].to_numpy()})
    if not runs:
        raise FileNotFoundError(f"No prediction files with mask {mask} in {PREDS}")
    return runs


def _order(values, preferred):
    return [v for v in preferred if v in values] + sorted(set(values) - set(preferred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", type=float, default=0.0)
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    runs = load_preds(args.mask)
    out = ROOT / "results" / "calibration"
    figs = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    splits = _order({r["split"] for r in runs}, SPLIT_ORDER)
    models = _order({r["model"] for r in runs}, MODEL_ORDER)

    rows = []
    fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 5), squeeze=False)
    for ax, split in zip(axes[0], splits):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        prevalence = None
        for model in models:
            rs = [r for r in runs if r["split"] == split and r["model"] == model]
            if not rs:
                continue
            per_seed = pd.DataFrame([{
                "actual": r["y"].mean(), "predicted": r["p"].mean(),
                "brier": brier_score_loss(r["y"], r["p"]), "ece": ece(r["y"], r["p"], args.bins),
            } for r in rs])
            mean, std = per_seed.mean(), per_seed.std(ddof=1).fillna(0.0)
            rows.append({"split": split, "model": model, "n_seeds": len(rs),
                         "actual_pos_rate": mean["actual"],
                         "mean_pred": mean["predicted"], "mean_pred_std": std["predicted"],
                         "pred_to_actual": mean["predicted"] / mean["actual"],
                         "brier": mean["brier"], "brier_std": std["brier"],
                         "ece": mean["ece"], "ece_std": std["ece"]})
            y = np.concatenate([r["y"] for r in rs])
            p = np.concatenate([r["p"] for r in rs])
            frac_pos, mean_pred = calibration_curve(y, p, n_bins=args.bins, strategy="uniform")
            ax.plot(mean_pred, frac_pos, marker="o", label=MODEL_NAMES.get(model, model))
            prevalence = y.mean()
        if prevalence is not None:
            ax.axhline(prevalence, color="gray", ls=":", lw=1)
            ax.text(0.98, prevalence + 0.015, f"test positive rate {prevalence:.0%}",
                    ha="right", va="bottom", fontsize=8, color="gray")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted probability",
               ylabel="actual fraction of positives", title=f"{split} split")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Calibration on clean test data ({args.bins} bins, {len({r['seed'] for r in runs})} seeds pooled)")
    fig.tight_layout()
    suffix = "" if args.mask == 0 else f"_mask{args.mask}"
    fig_path = figs / f"calibration{suffix}.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame(rows)
    table.to_csv(out / f"calibration{suffix}.csv", index=False)
    lines = ["# Calibration (clean test)", "",
             "Mean predicted probability vs. actual positive rate; ratio < 1 means underprediction. "
             "Mean ± std over seeds.", "",
             "| split | model | actual rate | mean predicted | predicted / actual | Brier | ECE |",
             "|---|---|---|---|---|---|---|"]
    for r in table.itertuples(index=False):
        lines.append(f"| {r.split} | {MODEL_NAMES.get(r.model, r.model)} | {r.actual_pos_rate:.3f} | "
                     f"{r.mean_pred:.3f} ± {r.mean_pred_std:.3f} | {r.pred_to_actual:.2f} | "
                     f"{r.brier:.3f} ± {r.brier_std:.3f} | {r.ece:.3f} ± {r.ece_std:.3f} |")
    md = "\n".join(lines) + "\n"
    (out / f"calibration{suffix}.md").write_text(md)
    print(md)
    print(f"figure -> {fig_path}")
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
