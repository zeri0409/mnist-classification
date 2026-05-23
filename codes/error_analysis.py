"""Part C Direction 5: confusion matrix, misclassified examples, conv-kernel visualization."""
import argparse
import os

import numpy as np

from mynn.data import load_mnist
from mynn.models import Model_MLP, Model_CNN
from mynn.runner import evaluate
from draw_tools.simple_viz import save_heatmap_svg, save_image_grid_svg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset/MNIST")
    p.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_prefix", default="figs/error")
    args = p.parse_args()

    os.makedirs("figs", exist_ok=True)
    _, _, (x, y) = load_mnist(args.data_dir)
    m = Model_MLP() if args.model == "mlp" else Model_CNN()
    m.load(args.checkpoint)
    _, acc, pred = evaluate(m, x, y, batch_size=128)

    cm = np.zeros((10, 10), dtype=int)
    for t, pd in zip(y, pred):
        cm[t, pd] += 1

    save_heatmap_svg(
        args.out_prefix + "_confusion_matrix.svg",
        cm,
        title=f"Confusion matrix, acc={acc:.4f}",
        x_label="predicted",
        y_label="true",
    )

    wrong = np.where(pred != y)[0][:16]
    save_image_grid_svg(
        args.out_prefix + "_misclassified.svg",
        x[wrong],
        rows=4,
        cols=4,
        scale=4,
        title="Misclassified test images",
    )

    if args.model == "cnn":
        W = m.layers[0].params["W"][:, 0]
        W = (W - W.min()) / (W.max() - W.min() + 1e-8)
        save_image_grid_svg(
            args.out_prefix + "_conv_kernels.svg",
            W[:, None],
            rows=4,
            cols=4,
            scale=10,
            title="First-layer convolution kernels",
        )

    print("saved figures with prefix", args.out_prefix)


if __name__ == "__main__":
    main()
