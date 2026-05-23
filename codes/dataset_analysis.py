import json
import os

import numpy as np

from draw_tools.simple_viz import save_bar_chart_svg, save_image_grid_svg
from mynn.data import load_mnist


def main():
    os.makedirs("figs", exist_ok=True)
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist("dataset/MNIST")

    train_counts = np.bincount(ytr, minlength=10)
    val_counts = np.bincount(yva, minlength=10)
    test_counts = np.bincount(yte, minlength=10)

    labels = [str(i) for i in range(10)]
    save_bar_chart_svg(
        "figs/mnist_class_distribution.svg",
        labels,
        {
            "train": train_counts.tolist(),
            "validation": val_counts.tolist(),
            "test": test_counts.tolist(),
        },
        title="MNIST class distribution",
        y_label="count",
    )

    mean_all = xtr.mean(axis=0, keepdims=True)
    mean_per_class = np.stack([xtr[ytr == i].mean(axis=0) for i in range(10)], axis=0)
    sample_per_class = np.stack([xtr[ytr == i][0] for i in range(10)], axis=0)

    save_image_grid_svg(
        "figs/mnist_samples_per_class.svg",
        sample_per_class,
        rows=2,
        cols=5,
        scale=6,
        title="One training example per class",
    )
    save_image_grid_svg(
        "figs/mnist_mean_per_class.svg",
        mean_per_class,
        rows=2,
        cols=5,
        scale=6,
        title="Average image of each class",
    )
    save_image_grid_svg(
        "figs/mnist_global_mean.svg",
        mean_all,
        rows=1,
        cols=1,
        scale=8,
        title="Global mean training image",
    )

    stats = {
        "train_size": int(len(xtr)),
        "val_size": int(len(xva)),
        "test_size": int(len(xte)),
        "train_class_counts": train_counts.tolist(),
        "val_class_counts": val_counts.tolist(),
        "test_class_counts": test_counts.tolist(),
        "train_pixel_mean": float(xtr.mean()),
        "train_pixel_std": float(xtr.std()),
        "train_nonzero_ratio": float((xtr > 0).mean()),
    }
    with open("figs/mnist_dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("saved dataset analysis figures and stats to figs/")


if __name__ == "__main__":
    main()
