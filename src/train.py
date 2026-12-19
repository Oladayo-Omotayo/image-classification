"""CIFAR-10 image classification with classical machine learning (scikit-learn).

Approach
--------
No deep-learning framework is used locally. Each 32x32 colour image is
downsampled to 16x16 by 2x2 block averaging (768 pixel features), standardised,
compressed with PCA (128 whitened components), and classified by one of four
models: logistic regression, RBF-kernel SVM, random forest, or an MLP.

Methodology
-----------
* A stratified subset of the official training set (12,000 images) is split
  into 10,000 train / 2,000 validation. The four models are compared on the
  validation split only.
* The best model is retrained on all 12,000 images and evaluated once on a
  stratified 3,000-image subset of the official test set.
* Scaler and PCA live inside each sklearn Pipeline, so they are fitted on
  training data only (no leakage from validation/test).

Outputs: figures/*.svg and results/metrics.json.

Usage:
    python src/download_data.py   # once, ~163 MB download into data/
    python src/train.py
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import EXPECTED_MD5, ensure_data  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT_ROOT / "figures"
RESULTS = PROJECT_ROOT / "results"

RANDOM_STATE = 42
TRAIN_PER_CLASS = 1_200   # 12,000-image training pool (of 50,000 available)
TEST_PER_CLASS = 300      # 3,000-image test subset (of 10,000 available)
VAL_SIZE = 2_000
N_PCA = 128

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }
)
ACCENT = "#2a6f97"
ACCENT2 = "#e07a5f"


# --------------------------------------------------------------------------- #
# Data loading / features
# --------------------------------------------------------------------------- #
def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as fh:
        batch = pickle.load(fh, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.asarray(batch["labels"])


def load_cifar10(batch_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x, train_y = [], []
    for i in range(1, 6):
        x, y = load_batch(batch_dir / f"data_batch_{i}")
        train_x.append(x)
        train_y.append(y)
    test_x, test_y = load_batch(batch_dir / "test_batch")
    return (
        np.concatenate(train_x),
        np.concatenate(train_y),
        test_x,
        test_y,
    )


def stratified_subset(
    x: np.ndarray, y: np.ndarray, per_class: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.concatenate(
        [rng.choice(np.where(y == c)[0], size=per_class, replace=False) for c in range(10)]
    )
    rng.shuffle(idx)
    return x[idx], y[idx]


def featurise(images: np.ndarray) -> np.ndarray:
    """32x32x3 uint8 -> 768 float features (16x16x3 block-averaged, scaled 0-1)."""
    n = len(images)
    down = images.reshape(n, 16, 2, 16, 2, 3).mean(axis=(2, 4))
    return (down / 255.0).reshape(n, -1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, format="svg")
    plt.close(fig)
    print(f"  wrote figures/{name}")


def fig_example_grid(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.4))
    for c, ax in enumerate(axes.flat):
        img = x[rng.choice(np.where(y == c)[0])]
        ax.imshow(img, interpolation="nearest")
        ax.set_title(CLASS_NAMES[c], fontsize=10)
        ax.axis("off")
    fig.suptitle("CIFAR-10: one example per class (32×32 pixels)", fontsize=12)
    save(fig, "example_grid.svg")


def fig_mean_images(x: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.4))
    for c, ax in enumerate(axes.flat):
        ax.imshow(x[y == c].mean(axis=0).astype(np.uint8), interpolation="nearest")
        ax.set_title(CLASS_NAMES[c], fontsize=10)
        ax.axis("off")
    fig.suptitle("Mean image per class — objects are unaligned, so means blur out", fontsize=12)
    save(fig, "mean_images.svg")


def fig_channel_distributions(x: np.ndarray) -> None:
    sample = x.reshape(-1, 3)[::37]  # subsample pixels for speed
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for ch, colour in enumerate(["#c0392b", "#27ae60", "#2471a3"]):
        ax.hist(sample[:, ch], bins=64, histtype="step", linewidth=1.6,
                color=colour, label="RGB"[ch])
    ax.set_xlabel("Pixel intensity (0–255)")
    ax.set_ylabel("Pixel count (subsampled)")
    ax.set_title("Colour-channel intensity distributions (training subset)")
    ax.legend(title="Channel")
    sns.despine(ax=ax)
    save(fig, "channel_distributions.svg")


def fig_workflow() -> None:
    """Plain-English workflow diagram used at the top of the README."""
    steps = [
        ("1. Collect\nphotos", "12,000 labelled\nCIFAR-10 images"),
        ("2. Shrink &\nsummarise", "16×16 pixels,\nthen PCA"),
        ("3. Try four\napproaches", "logistic reg., SVM,\nrandom forest, MLP"),
        ("4. Pick the\nbest fairly", "2,000 held-out\nvalidation images"),
        ("5. Final test", "3,000 unseen\ntest images"),
    ]
    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    for i, (title, detail) in enumerate(steps):
        x = 0.15 + i * 2.0
        from matplotlib.patches import FancyBboxPatch

        box = FancyBboxPatch((x, 0.45), 1.7, 1.35,
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor="#eaf2f8", edgecolor=ACCENT, linewidth=1.4)
        ax.add_patch(box)
        ax.text(x + 0.85, 1.42, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#1b3a4b")
        ax.text(x + 0.85, 0.82, detail, ha="center", va="center",
                fontsize=8.5, color="#44546a")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.97, 1.12), xytext=(x + 1.74, 1.12),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.6))
    save(fig, "workflow.svg")


def fig_model_comparison(rows: list[dict]) -> None:
    names = [r["model"] for r in rows]
    accs = [r["val_accuracy"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(names[::-1], accs[::-1], color=ACCENT, height=0.55)
    bars[0].set_color(ACCENT2)  # best model is last in `rows` order -> first reversed
    ax.axvline(10, color="grey", linestyle="--", linewidth=1)
    ax.text(10.4, len(names) - 0.4, "chance (10%)", color="grey", fontsize=9)
    for bar, acc in zip(bars, accs[::-1]):
        ax.text(acc + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{acc:.1f}%", va="center", fontsize=10)
    ax.set_xlim(0, max(accs) * 1.18)
    ax.set_xlabel("Validation accuracy (%) — 2,000 held-out training images")
    ax.set_title("Classical models on pixel + PCA features")
    sns.despine(ax=ax)
    save(fig, "model_comparison.svg")


def fig_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model: str) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(
        cm_norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=0.75,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Share of true class"}, ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix — {model}, test subset (n={len(y_true):,})\n"
                 "cell = count, colour = row-normalised share")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    save(fig, "confusion_matrix.svg")
    return cm


def fig_misclassified(
    x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, top_pairs: list[tuple[int, int, int]]
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(8.5, 3.8))
    shown = 0
    for true_c, pred_c, _ in top_pairs:
        for idx in np.where((y_true == true_c) & (y_pred == pred_c))[0][:2]:
            if shown >= 10:
                break
            ax = axes.flat[shown]
            ax.imshow(x[idx], interpolation="nearest")
            ax.set_title(f"{CLASS_NAMES[true_c]} → {CLASS_NAMES[pred_c]}", fontsize=9)
            ax.axis("off")
            shown += 1
    for ax in axes.flat[shown:]:
        ax.axis("off")
    fig.suptitle("Misclassified test examples from the most common confusions", fontsize=12)
    save(fig, "misclassified_examples.svg")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_models() -> dict[str, Pipeline]:
    def pipe(clf) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=N_PCA, whiten=True, random_state=RANDOM_STATE)),
                ("clf", clf),
            ]
        )

    return {
        "Logistic regression": pipe(
            LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
        ),
        # cache_size only affects speed, not the fitted model.
        "SVM (RBF)": pipe(
            SVC(C=10.0, gamma="scale", cache_size=1000, random_state=RANDOM_STATE)
        ),
        "Random forest": pipe(
            RandomForestClassifier(
                n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        ),
        "MLP (256)": pipe(
            MLPClassifier(
                hidden_layer_sizes=(256,), alpha=0.01, max_iter=80,
                early_stopping=True, random_state=RANDOM_STATE,
            )
        ),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    start = time.time()
    rng = np.random.default_rng(RANDOM_STATE)

    batch_dir = ensure_data()
    x_all, y_all, x_test_all, y_test_all = load_cifar10(batch_dir)
    print(f"Loaded CIFAR-10: train {x_all.shape}, test {x_test_all.shape}")

    x_pool, y_pool = stratified_subset(x_all, y_all, TRAIN_PER_CLASS, rng)
    x_test, y_test = stratified_subset(x_test_all, y_test_all, TEST_PER_CLASS, rng)
    del x_all, x_test_all  # keep memory modest on small machines
    print(f"Subsets: training pool {len(x_pool):,}, test {len(x_test):,}")

    print("EDA figures ...", flush=True)
    fig_workflow()
    fig_example_grid(x_pool, y_pool, rng)
    fig_mean_images(x_pool, y_pool)
    fig_channel_distributions(x_pool)

    channel_means = x_pool.reshape(-1, 3).mean(axis=0)
    channel_stds = x_pool.reshape(-1, 3).std(axis=0)

    x_train, x_val, y_train, y_val = train_test_split(
        x_pool, y_pool, test_size=VAL_SIZE, stratify=y_pool, random_state=RANDOM_STATE
    )
    feats_train, feats_val = featurise(x_train), featurise(x_val)
    feats_pool, feats_test = featurise(x_pool), featurise(x_test)
    print(f"Features: {feats_train.shape[1]} pixel features -> PCA({N_PCA})")

    print("Comparing models on the validation split ...")
    rows: list[dict] = []
    for name, model in make_models().items():
        t0 = time.time()
        model.fit(feats_train, y_train)
        pred = model.predict(feats_val)
        row = {
            "model": name,
            "val_accuracy": round(float(accuracy_score(y_val, pred)), 4),
            "val_macro_f1": round(float(f1_score(y_val, pred, average="macro")), 4),
            "fit_seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"  {name:<22} val acc {row['val_accuracy']:.4f}  "
              f"macro-F1 {row['val_macro_f1']:.4f}  ({row['fit_seconds']}s)")

    rows.sort(key=lambda r: r["val_accuracy"])
    fig_model_comparison(rows)
    best_name = rows[-1]["model"]
    print(f"Best on validation: {best_name}. Retraining on all {len(x_pool):,} images ...")

    best = make_models()[best_name]
    t0 = time.time()
    best.fit(feats_pool, y_pool)
    refit_seconds = round(time.time() - t0, 1)
    pca_variance = float(best.named_steps["pca"].explained_variance_ratio_.sum())

    y_pred = best.predict(feats_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_f1 = float(f1_score(y_test, y_pred, average="macro"))
    print(f"TEST accuracy {test_acc:.4f}  macro-F1 {test_f1:.4f}  (n={len(y_test):,})")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))

    cm = fig_confusion_matrix(y_test, y_pred, best_name)
    pairs = sorted(
        ((int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j),
        reverse=True,
    )
    top_pairs = [(i, j, count) for count, i, j in pairs[:5]]
    fig_misclassified(x_test, y_test, y_pred, top_pairs)

    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, digits=4, output_dict=True
    )
    metrics = {
        "dataset": "CIFAR-10 (University of Toronto), official train/test split",
        "archive_md5": EXPECTED_MD5,
        "config": {
            "random_state": RANDOM_STATE,
            "train_pool_images": int(len(x_pool)),
            "validation_images": int(len(x_val)),
            "test_images": int(len(x_test)),
            "features": "16x16x3 block-averaged colour pixels (768) -> "
                        f"StandardScaler -> PCA({N_PCA}, whitened)",
            "pca_explained_variance_ratio": round(pca_variance, 4),
        },
        "eda": {
            "channel_means_rgb": [round(float(v), 2) for v in channel_means],
            "channel_stds_rgb": [round(float(v), 2) for v in channel_stds],
        },
        "validation_comparison": rows,
        "best_model": best_name,
        "best_model_refit_seconds": refit_seconds,
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall": round(report[name]["recall"], 4),
                "f1": round(report[name]["f1-score"], 4),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "top_confusions": [
            {"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": count}
            for i, j, count in top_pairs
        ],
        "total_runtime_seconds": round(time.time() - start, 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote results/metrics.json  (total {metrics['total_runtime_seconds']}s)")


if __name__ == "__main__":
    main()
