"""Full evaluation report with plots, the script version of notebooks/evaluate_colab.ipynb.

Writes accuracy, precision, recall, F1, specificity, MCC and AUC tables, confusion
matrices, ROC and precision-recall curves, score distributions, a threshold sweep,
calibration, per-generator results and JPEG/resize robustness to one folder.

python -m regiondet.whole_image.report --checkpoint checkpoints/whole_image \
    --test "OpenFake test=data/test_openfake.csv" --out results/report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score,  # noqa: E402
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader  # noqa: E402

from .data import ManifestDataset, read_manifest  # noqa: E402
from .evaluate import degraded_transform  # noqa: E402
from .model import autocast, load_detector, pick_device  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

METRICS = ["Accuracy", "Balanced accuracy", "Precision (AI)", "Recall (AI)", "F1 (AI)",
           "Specificity (real)", "F1 (real)", "Macro F1", "MCC", "ROC AUC", "Average precision"]


def metric_row(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(set(y.tolist())) == 2
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Precision (AI)": precision_score(y, pred, zero_division=0),
        "Recall (AI)": recall_score(y, pred, zero_division=0),
        "F1 (AI)": f1_score(y, pred, zero_division=0),
        "Specificity (real)": tn / max(1, tn + fp),
        "F1 (real)": f1_score(1 - y, 1 - pred, zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
        "ROC AUC": roc_auc_score(y, p) if both else float("nan"),
        "Average precision": average_precision_score(y, p) if both else float("nan"),
    }


class Scorer:
    def __init__(self, checkpoint, cache_dir, batch_size=32, workers=2):
        self.device = pick_device()
        self.model, self.info = load_detector(checkpoint, device=self.device)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.batch_size, self.workers = batch_size, workers
        self.tag = Path(checkpoint).name

    @torch.no_grad()
    def __call__(self, name, rows, condition="clean"):
        key = self.cache / f"{self.tag}_{name.replace(' ', '_')}_{condition}_{len(rows)}.npy"
        if key.exists():
            return np.load(key)
        loader = DataLoader(ManifestDataset(rows, degraded_transform(condition)),
                            batch_size=self.batch_size, num_workers=self.workers)
        out = []
        for i, (x, _) in enumerate(loader):
            with autocast(self.device):
                out.append(torch.sigmoid(self.model(x.to(self.device)).float()).cpu().numpy())
            if i % 10 == 0:
                print(f"  {name} [{condition}] {min(len(rows), (i + 1) * self.batch_size)}/{len(rows)}",
                      flush=True)
        p = np.concatenate(out) if out else np.zeros(0)
        np.save(key, p)
        return p


def plot_confusions(Y, P, names, thr, path):
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 8.5), squeeze=False)
    for k, n in enumerate(names):
        cm = confusion_matrix(Y[n], (P[n] >= thr).astype(int), labels=[0, 1])
        for r, normalize in enumerate([False, True]):
            ax = axes[r, k]
            shown = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) if normalize else cm
            ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else max(1, shown.max()))
            for i in range(2):
                for j in range(2):
                    txt = f"{shown[i, j] * 100:.1f}%\n({cm[i, j]})" if normalize else f"{cm[i, j]}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=12,
                            color="white" if shown[i, j] > shown.max() * 0.6 else "black")
            ax.set_xticks([0, 1], ["Real", "AI-generated"])
            ax.set_yticks([0, 1], ["Real", "AI-generated"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.grid(False)
            ax.set_title(f"{n}\n({'% of each actual class' if normalize else 'counts'})")
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()


def plot_curves(Y, P, names, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for n in names:
        if len(set(Y[n].tolist())) < 2:
            continue
        fpr, tpr, _ = roc_curve(Y[n], P[n])
        a1.plot(fpr, tpr, lw=2, label=f"{n} (AUC {roc_auc_score(Y[n], P[n]):.3f})")
        pr, rc, _ = precision_recall_curve(Y[n], P[n])
        a2.plot(rc, pr, lw=2, label=f"{n} (AP {average_precision_score(Y[n], P[n]):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    a1.set(xlabel="False positive rate (real photos flagged as AI)",
           ylabel="True positive rate (AI caught)", title="ROC curve")
    a2.set(xlabel="Recall (AI caught)", ylabel="Precision", title="Precision-recall curve")
    a1.legend(loc="lower right", fontsize=9); a2.legend(loc="lower left", fontsize=9)
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()


def plot_distributions(Y, P, names, thr, path):
    fig, axes = plt.subplots(1, len(names), figsize=(5.7 * len(names), 4.5), squeeze=False)
    bins = np.linspace(0, 1, 41)
    for ax, n in zip(axes[0], names):
        ax.hist(P[n][Y[n] == 0], bins=bins, alpha=0.65, label="Real", color="tab:blue")
        ax.hist(P[n][Y[n] == 1], bins=bins, alpha=0.65, label="AI-generated", color="tab:red")
        ax.axvline(thr, color="k", ls="--", lw=1, label="Threshold")
        ax.set(title=n, xlabel="Predicted probability of AI", ylabel="Images"); ax.legend()
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()


def plot_threshold_calibration(Y, P, names, all_y, all_p, thr, path):
    ts = np.linspace(0.05, 0.95, 91)
    keys = ["Balanced accuracy", "Precision (AI)", "Recall (AI)", "F1 (AI)", "Specificity (real)"]
    sweep = {k: [] for k in keys}
    for t in ts:
        m = metric_row(all_y, all_p, t)
        for k in keys:
            sweep[k].append(m[k])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    for k in keys:
        a1.plot(ts, sweep[k], lw=2, label=k)
    a1.axvline(thr, color="k", ls="--", lw=1)
    a1.set(xlabel="Threshold", ylabel="Score", title="Metrics vs threshold (all test sets)",
           ylim=(0, 1.02)); a1.legend(fontsize=9)
    for n in names:
        frac, mean = calibration_curve(Y[n], P[n], n_bins=10, strategy="uniform")
        a2.plot(mean, frac, "o-", lw=2, label=n)
    a2.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    a2.set(xlabel="Predicted probability of AI", ylabel="Actual share of AI images",
           title="Calibration"); a2.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()
    best = int(np.argmax(sweep["Balanced accuracy"]))
    return float(ts[best]), float(sweep["Balanced accuracy"][best])


def per_generator_rows(name, y, p, g, trained_on, thr):
    out = []
    fake_names = set(g[y == 1])
    for gen in sorted(set(g)):
        for lab in (0, 1):
            m = (g == gen) & (y == lab)
            if not m.any():
                continue
            kind = "real" if lab == 0 else ("fake, seen" if gen.lower() in trained_on else "fake, unseen")
            label = f"{gen} (real)" if lab == 0 and gen in fake_names else gen
            out.append({"test_set": name, "source": label, "type": kind, "images": int(m.sum()),
                        "correct": float(((p[m] >= thr).astype(int) == lab).mean()),
                        "mean_ai_score": float(p[m].mean())})
    return out


def plot_per_generator(pg, names, path):
    colors = {"real": "tab:blue", "fake, seen": "tab:orange", "fake, unseen": "tab:red"}
    sets = [n for n in names if sum(r["test_set"] == n for r in pg) > 2]
    if not sets:
        return
    heights = [max(3, 0.32 * sum(r["test_set"] == n for r in pg)) for n in sets]
    fig, axes = plt.subplots(1, len(sets), figsize=(8.5 * len(sets), max(heights) + 1.5), squeeze=False)
    for ax, n in zip(axes[0], sets):
        d = sorted([r for r in pg if r["test_set"] == n], key=lambda r: r["correct"])
        ax.barh([r["source"] for r in d], [r["correct"] * 100 for r in d],
                color=[colors[r["type"]] for r in d])
        for yy, r in enumerate(d):
            ax.text(r["correct"] * 100 + 1, yy, f"{r['correct'] * 100:.0f}% (n={r['images']})",
                    va="center", fontsize=8)
        ax.axvline(50, color="k", ls=":", lw=1)
        ax.set(xlim=(0, 115), xlabel="Correctly classified (%)", title=n)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, ["Real photos", "AI, generator seen in training", "AI, generator never seen"],
               loc="lower center", ncol=3)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(path, bbox_inches="tight"); plt.close()


def plot_robustness(rob, path):
    conds = list(rob)
    keys = ["Balanced accuracy", "F1 (AI)", "Specificity (real)", "ROC AUC"]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1.5) * 0.2, [rob[c][k] for c in conds], width=0.2, label=k)
    ax.set_xticks(x, conds)
    ax.set(ylim=(0.5, 1.0), ylabel="Score", title="After JPEG compression and resizing")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close()


def fmt_table(rows: dict, cols: list[str]) -> str:
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(
            "n/a" if m[c] != m[c] else (f"{m[c]:.3f}" if c in ("MCC", "ROC AUC", "Average precision")
                                        else f"{m[c] * 100:.1f}%") for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/whole_image")
    ap.add_argument("--test", nargs="+", required=True, metavar="NAME=MANIFEST")
    ap.add_argument("--robustness-on", default=None,
                    help="Test set to repeat with JPEG/resize (default: the first)")
    ap.add_argument("--no-robustness", action="store_true")
    ap.add_argument("--out", default="results/report")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scorer = Scorer(a.checkpoint, out / "cache", a.batch_size, a.workers)
    info = scorer.info
    thr = float(info.get("threshold", 0.5))
    trained_on = {g.lower() for g in info.get("trained_on_generators", [])}
    print(f"Model: {info.get('method')} on {info.get('backbone')}, device {scorer.device}")

    sets = dict(t.split("=", 1) for t in a.test)
    rows = {n: read_manifest(m) for n, m in sets.items()}
    Y = {n: np.array([r.label for r in rows[n]]) for n in rows}
    G = {n: np.array([r.generator for r in rows[n]]) for n in rows}
    P = {n: scorer(n, rows[n]) for n in rows}
    names = list(rows)
    all_y = np.concatenate([Y[n] for n in names]); all_p = np.concatenate([P[n] for n in names])

    table = {n: metric_row(Y[n], P[n], thr) for n in names}
    if len(names) > 1:
        table["All test sets"] = metric_row(all_y, all_p, thr)
    reports = {n: classification_report(Y[n], (P[n] >= thr).astype(int), labels=[0, 1],
                                        target_names=["Real", "AI-generated"], digits=3,
                                        zero_division=0) for n in names}
    plot_names = names + (["All test sets"] if len(names) > 1 else [])
    YY = {**Y, "All test sets": all_y}; PP = {**P, "All test sets": all_p}
    plot_confusions(YY, PP, plot_names, thr, out / "confusion_matrices.png")
    plot_curves(YY, PP, plot_names, out / "roc_pr_curves.png")
    plot_distributions(Y, P, names, thr, out / "score_distributions.png")
    best_t, best_b = plot_threshold_calibration(YY, PP, plot_names, all_y, all_p, thr,
                                                out / "threshold_calibration.png")
    pg = [r for n in names for r in per_generator_rows(n, Y[n], P[n], G[n], trained_on, thr)]
    plot_per_generator(pg, names, out / "per_generator.png")

    rob = {}
    if not a.no_robustness:
        rn = a.robustness_on or names[0]
        for c in ["clean", "jpeg75", "jpeg50", "half_size"]:
            rob[c] = metric_row(Y[rn], P[rn] if c == "clean" else scorer(rn, rows[rn], c), thr)
        plot_robustness(rob, out / "robustness.png")

    json.dump({"model": info.get("method"), "backbone": info.get("backbone"), "threshold": thr,
               "metrics": table, "robustness": rob, "per_generator": pg,
               "best_threshold": {"threshold": best_t, "balanced_accuracy": best_b}},
              open(out / "report.json", "w"), indent=2)

    md = ["# Evaluation report", "",
          f"Model: {info.get('method')} on `{info.get('backbone')}`. Threshold {thr}. "
          "AI-generated is the positive class.", "",
          fmt_table(table, ["Accuracy", "Precision (AI)", "Recall (AI)", "F1 (AI)",
                            "Specificity (real)", "Macro F1", "MCC", "ROC AUC"]), ""]
    for n in names:
        md += [f"### {n}", "", "```", reports[n].rstrip(), "```", ""]
    md += ["![Confusion matrices](confusion_matrices.png)", "",
           "![ROC and precision-recall curves](roc_pr_curves.png)", "",
           "![Score distributions](score_distributions.png)", "",
           "![Threshold sweep and calibration](threshold_calibration.png)", "",
           "![Per generator](per_generator.png)", ""]
    if rob:
        md += [f"### Robustness ({a.robustness_on or names[0]})", "",
               fmt_table(rob, ["Accuracy", "Balanced accuracy", "F1 (AI)", "Specificity (real)", "ROC AUC"]),
               "", "![Robustness](robustness.png)", ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + fmt_table(table, ["Accuracy", "Precision (AI)", "Recall (AI)", "F1 (AI)", "ROC AUC"]))
    for n in names:
        print(f"\n=== {n} ===\n{reports[n]}")
    print(f"Report, plots and tables saved in {out}")


if __name__ == "__main__":
    main()
