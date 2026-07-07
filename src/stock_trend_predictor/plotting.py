from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_price_trend(frame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(frame["Date"], frame["Close"], label="Close", linewidth=2)
    ax.plot(frame["Date"], frame["MA5"], label="MA5", linewidth=1.5)
    ax.plot(frame["Date"], frame["MA20"], label="MA20", linewidth=1.5)
    ax.set_title("Price Trend with Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(confusion: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    image = ax.imshow(confusion, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["DOWN", "UP"])
    ax.set_yticklabels(["DOWN", "UP"])

    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            ax.text(column, row, int(confusion[row, column]), ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names, output_path: Path, title: str) -> bool:
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("randomforestclassifier", model)

    if not hasattr(estimator, "feature_importances_"):
        return False

    importances = estimator.feature_importances_
    ordering = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(feature_names)), importances[ordering])
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[index] for index in ordering], rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True
