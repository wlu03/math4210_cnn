"""
analyze_results.py
Aggregates all five model result CSVs (CNN, Random Forest, SVM, Logistic Regression, KNN)
across ORL Faces, MNIST, Fashion-MNIST, and CIFAR-10, exports summary_results.csv,
and generates four presentation-ready figures in figures/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Dynamic paths so script works from any working directory
ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

MODEL_FILES = [
    ("CNN", "nn_results.csv"),
    ("Random Forest", "rf_results.csv"),
    ("SVM*", "svm_results.csv"),
    ("Logistic Reg", "lr_results.csv"),
    ("KNN", "knn_results.csv"),
]

DATASET_ORDER = ["orl", "mnist", "fashion", "cifar10"]
DATASET_LABELS = {
    "orl": "ORL Faces\n(n=280, 40 cls)",
    "mnist": "MNIST\n(n=60k, 10 cls)",
    "fashion": "Fashion-MNIST\n(n=60k, 10 cls)",
    "cifar10": "CIFAR-10\n(n=50k, RGB)",
}
DATASET_SHORT = {
    "orl": "ORL Faces",
    "mnist": "MNIST",
    "fashion": "Fashion-MNIST",
    "cifar10": "CIFAR-10",
}

COLORS = {
    "CNN": "#1d4ed8",            # Bold royal blue (hero model)
    "Random Forest": "#059669",  # Emerald green
    "SVM*": "#d97706",           # Amber
    "Logistic Reg": "#7c3aed",   # Purple
    "KNN": "#64748b",            # Slate gray
}


def load_all_results() -> pd.DataFrame:
    frames = []
    for model_name, filename in MODEL_FILES:
        df = pd.read_csv(ROOT / filename)
        df["model"] = model_name
        df["total_seconds"] = df["train_seconds"] + df["predict_seconds"]
        df["overfit_gap"] = df["train_accuracy"] - df["accuracy"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["dataset", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            n_train=("n_train", "first"),
            n_test=("n_test", "first"),
            test_acc_mean=("accuracy", "mean"),
            test_acc_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            train_acc_mean=("train_accuracy", "mean"),
            overfit_gap_mean=("overfit_gap", "mean"),
            train_sec_mean=("train_seconds", "mean"),
            predict_sec_mean=("predict_seconds", "mean"),
            total_sec_mean=("total_seconds", "mean"),
        )
    )
    agg["test_acc_std"] = agg["test_acc_std"].fillna(0.0)
    agg["dataset"] = pd.Categorical(agg["dataset"], categories=DATASET_ORDER, ordered=True)
    model_order = [m for m, _ in MODEL_FILES]
    agg["model"] = pd.Categorical(agg["model"], categories=model_order, ordered=True)
    return agg.sort_values(["dataset", "model"]).reset_index(drop=True)


def plot_test_accuracy(summary: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)

    models = [m for m, _ in MODEL_FILES]
    n_models = len(models)
    x = np.arange(len(DATASET_ORDER))
    width = 0.155

    for idx, model in enumerate(models):
        sub = summary[summary["model"] == model].set_index("dataset").loc[DATASET_ORDER]
        means = sub["test_acc_mean"].values * 100
        stds = sub["test_acc_std"].values * 100
        offset = (idx - (n_models - 1) / 2) * width

        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            label=model,
            color=COLORS[model],
            edgecolor="#0f172a",
            linewidth=0.8,
            zorder=3,
        )
        # Error bars only where std > 0 (ORL 5 seeds)
        for i, (bar, m, s) in enumerate(zip(bars, means, stds)):
            if s > 0:
                ax.errorbar(
                    bar.get_x() + bar.get_width() / 2,
                    m,
                    yerr=s,
                    fmt="none",
                    ecolor="#0f172a",
                    elinewidth=1.2,
                    capsize=3,
                    zorder=4,
                )
            label_y = m + (s if s > 0 else 0) + 1.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                f"{m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if model == "CNN" else "normal",
                color="#0f172a",
                rotation=90 if m > 80 else 0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_ORDER], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, 113)
    ax.set_title(
        "Test Accuracy Across Image Complexity & Dataset Size",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
        color="#0f172a",
    )
    ax.legend(loc="upper right", ncol=5, frameon=True, framealpha=0.95, fontsize=9.2)
    ax.grid(axis="y", alpha=0.35, zorder=0)

    fig.text(
        0.01,
        0.01,
        "*SVM trained on stratified n=10,000 subset for MNIST, Fashion-MNIST, and CIFAR-10 due to O(n²–n³) runtime. ORL error bars show ±1 SD across 5 seeds.",
        fontsize=8.2,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = FIG_DIR / "01_test_accuracy_comparison.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_overfitting_gap(summary: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=300, sharey=True)

    models = [m for m, _ in MODEL_FILES]
    y_pos = np.arange(len(models))
    xlims = {"fashion": (76, 105), "cifar10": (25, 108)}

    for ax, ds in zip(axes, ["fashion", "cifar10"]):
        sub = summary[summary["dataset"] == ds].set_index("model").loc[models]
        train_acc = sub["train_acc_mean"].values * 100
        test_acc = sub["test_acc_mean"].values * 100

        for i in range(len(models)):
            gap = train_acc[i] - test_acc[i]
            ax.plot([test_acc[i], train_acc[i]], [y_pos[i], y_pos[i]], color="#cbd5e1", lw=4.5, zorder=2)
            mid = (test_acc[i] + train_acc[i]) / 2
            ax.text(
                mid,
                y_pos[i] + 0.27,
                f"Δ = {gap:.1f}%",
                ha="center",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color="#b91c1c" if gap > 25 else "#334155",
            )

        ax.scatter(test_acc, y_pos, s=115, color="#1d4ed8", edgecolors="#0f172a", lw=1.2, label="Test Accuracy", zorder=4)
        ax.scatter(train_acc, y_pos, s=115, color="#ef4444", marker="D", edgecolors="#0f172a", lw=1.2, label="Train Accuracy", zorder=4)

        span = xlims[ds][1] - xlims[ds][0]
        for i in range(len(models)):
            close = (train_acc[i] - test_acc[i]) < span * 0.14
            t_dx = -span * 0.035 if close else 0.0
            tr_dx = span * 0.035 if close else 0.0
            ax.text(test_acc[i] + t_dx, y_pos[i] - 0.24, f"{test_acc[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#1d4ed8", fontweight="bold")
            ax.text(train_acc[i] + tr_dx, y_pos[i] - 0.24, f"{train_acc[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#b91c1c", fontweight="bold")

        ax.set_title(f"{DATASET_SHORT[ds]}: Train vs. Test Accuracy", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
        ax.set_xlim(*xlims[ds])
        ax.set_ylim(-0.65, len(models) - 0.35)
        ax.grid(axis="x", alpha=0.35)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models, fontsize=10.5, fontweight="bold")
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=9.8, bbox_to_anchor=(0.52, 0.94))
    fig.suptitle(
        "Overfitting Analysis: Classical Models Memorize Pixels While CNN Generalizes",
        fontsize=13.5,
        fontweight="bold",
        y=1.00,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    out = FIG_DIR / "02_overfitting_gap.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_runtime_vs_accuracy(summary: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    sub = summary[summary["dataset"] == "cifar10"].copy()
    models = [m for m, _ in MODEL_FILES]
    sub = sub.set_index("model").loc[models]

    y_pos = np.arange(len(models))
    train_s = sub["train_sec_mean"].values
    pred_s = sub["predict_sec_mean"].values
    total_s = sub["total_sec_mean"].values
    acc = sub["test_acc_mean"].values * 100

    # Left panel: stacked train + predict runtime
    ax1.barh(y_pos, train_s, color="#3b82f6", edgecolor="#0f172a", lw=0.9, label="Train Time (s)")
    ax1.barh(y_pos, pred_s, left=train_s, color="#f59e0b", edgecolor="#0f172a", lw=0.9, label="Predict Time (s)")
    for i, tot in enumerate(total_s):
        ax1.text(tot + 8, y_pos[i], f"{tot:.1f}s", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#0f172a")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=10.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Runtime on CIFAR-10 (Seconds)", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, max(total_s) * 1.18)
    ax1.set_title("CIFAR-10 Compute Cost (Train vs. Predict)", fontsize=11.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.2)
    ax1.grid(axis="x", alpha=0.35)

    # Right panel: Accuracy vs Total Runtime (log x-axis)
    for model in models:
        t = sub.loc[model, "total_sec_mean"]
        a = sub.loc[model, "test_acc_mean"] * 100
        ax2.scatter(t, a, s=180, color=COLORS[model], edgecolors="#0f172a", lw=1.4, zorder=4)
        dx, dy = (1.12, 1.5)
        ha = "left"
        if model == "SVM*":
            dx, dy, ha = (0.85, 2.2, "right")
        elif model == "CNN":
            dx, dy, ha = (1.0, -4.5, "center")
        ax2.annotate(
            f"{model}\n({a:.1f}%, {t:.1f}s)",
            xy=(t, a),
            xytext=(t * dx, a + dy),
            fontsize=8.8,
            fontweight="bold" if model == "CNN" else "normal",
            ha=ha,
            color="#0f172a",
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("Total Runtime — Log Scale (Seconds)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("CIFAR-10 Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(28, 76)
    ax2.set_xlim(15, 750)
    ax2.set_title("Accuracy vs. Runtime Trade-Off (CIFAR-10)", fontsize=11.8, fontweight="bold", pad=10)
    ax2.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        "Scalability on CIFAR-10: CNN Delivers Highest Accuracy Without SVM's Bottleneck",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
        color="#0f172a",
    )
    plt.tight_layout()
    out = FIG_DIR / "03_runtime_vs_accuracy.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def plot_orl_stability(df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)

    orl = df[df["dataset"] == "orl"].copy()
    models = [m for m, _ in MODEL_FILES]
    x = np.arange(len(models))

    for i, model in enumerate(models):
        vals = orl[orl["model"] == model]["accuracy"].values * 100
        mean_v, std_v = vals.mean(), vals.std(ddof=1)
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            color=COLORS[model],
            alpha=0.75,
            s=65,
            edgecolors="#0f172a",
            lw=0.8,
            zorder=3,
        )
        ax.errorbar(
            i,
            mean_v,
            yerr=std_v,
            fmt="D",
            color="#0f172a",
            markersize=7,
            elinewidth=2.0,
            capsize=6,
            zorder=4,
        )
        ax.text(
            i,
            mean_v + std_v + 1.2,
            f"{mean_v:.1f}% ± {std_v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(72, 104)
    ax.set_title(
        "Small-Data Regime (ORL Faces, n=280, p=4,096): 5-Seed Accuracy Stability",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
        color="#0f172a",
    )
    ax.grid(axis="y", alpha=0.35)
    fig.text(
        0.01,
        0.01,
        "Individual dots = 5 stratified train/test seeds (0–4). Diamonds + bars = mean ± 1 SD. When n << p and images are aligned, regularized Logistic Regression beats CNN.",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out = FIG_DIR / "04_orl_seed_stability.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    df = load_all_results()
    summary = build_summary(df)
    summary_path = ROOT / "summary_results.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary table: {summary_path}\n")

    # Print clean console summary
    piv = summary.pivot(index="dataset", columns="model", values="test_acc_mean") * 100
    print("=== Test Accuracy (%) ===")
    print(piv.round(2).to_string())
    print()

    plot_test_accuracy(summary)
    plot_overfitting_gap(summary)
    plot_runtime_vs_accuracy(summary)
    plot_orl_stability(df)
    print("\nAll figures generated successfully!")


if __name__ == "__main__":
    main()
