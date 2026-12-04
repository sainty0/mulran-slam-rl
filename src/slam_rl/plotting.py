"""Render the individual runs that passed report validation."""

from __future__ import annotations

from statistics import mean


def plot_comparison(report, output):
    import matplotlib.pyplot as plt

    groups = [(group["label"], group["ape_rmse_m"]) for group in report["groups"] if group["ape_rmse_m"]]
    failed = sum(group["failed_runs"] for group in report["groups"])
    if not groups:
        raise ValueError("the comparison has no successful runs to plot")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        labels = []
        for i, (label, scores) in enumerate(groups):
            labels.append(f"{label}\n(n={len(scores)})")
            offsets = [0.0] if len(scores) == 1 else [
                0.36 * (j / (len(scores) - 1) - 0.5) for j in range(len(scores))
            ]
            ax.scatter([i + offset for offset in offsets], scores, color="#305888")
            ax.hlines(mean(scores), i - 0.24, i + 0.24, color="#aa4526", linewidth=2)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("Translation APE RMSE (m)")
        ax.set_title(f"Replay comparison | {failed} failed runs")
        ax.grid(axis="y", alpha=0.25)
        fig.savefig(output, dpi=170)
    finally:
        plt.close(fig)
