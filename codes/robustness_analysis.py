"""Evaluate robustness under Gaussian noise, translations, rotations, and scaling."""
import argparse
import json
import os

import numpy as np

from mynn.data import load_mnist, add_gaussian_noise, translate_batch, rotate_batch, scale_batch
from mynn.models import Model_CNN, Model_MLP
from mynn.runner import evaluate


def build_model(model_name):
    return Model_MLP() if model_name == "mlp" else Model_CNN()


def parse_float_list(text):
    return [float(x) for x in text.split(",") if x.strip()]


def parse_int_list(text):
    return [int(x) for x in text.split(",") if x.strip()]


def parse_float_list(text):
    return [float(x) for x in text.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset/MNIST")
    p.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sigma_list", default="0.0,0.05,0.10,0.15,0.20")
    p.add_argument("--shift_list", default="0,1,2,3")
    p.add_argument("--angle_list", default="0,5,10,15")
    p.add_argument("--scale_list", default="1.0,0.95,0.90,1.05,1.10")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    _, _, (x, y) = load_mnist(args.data_dir)
    model = build_model(args.model)
    model.load(args.checkpoint)

    sigma_list = parse_float_list(args.sigma_list)
    shift_list = parse_int_list(args.shift_list)
    angle_list = parse_float_list(args.angle_list)
    scale_list = parse_float_list(args.scale_list)

    results = {"gaussian_noise": [], "translation": [], "rotation": [], "scaling": []}
    for sigma in sigma_list:
        xn = add_gaussian_noise(x, sigma)
        loss, acc, _ = evaluate(model, xn, y, batch_size=128)
        results["gaussian_noise"].append({"sigma": sigma, "loss": loss, "acc": acc})

    for shift in shift_list:
        shifts = np.full(x.shape[0], shift, dtype=np.int64)
        xt = translate_batch(x, shifts, shifts)
        loss, acc, _ = evaluate(model, xt, y, batch_size=128)
        results["translation"].append({"shift": shift, "loss": loss, "acc": acc})

    for angle in angle_list:
        angles = np.full(x.shape[0], angle, dtype=np.float32)
        xr = rotate_batch(x, angles)
        loss, acc, _ = evaluate(model, xr, y, batch_size=128)
        results["rotation"].append({"angle": angle, "loss": loss, "acc": acc})

    for scale in scale_list:
        scales = np.full(x.shape[0], scale, dtype=np.float32)
        xs = scale_batch(x, scales)
        loss, acc, _ = evaluate(model, xs, y, batch_size=128)
        results["scaling"].append({"scale": scale, "loss": loss, "acc": acc})

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"saved robustness results to {args.out_json}")


if __name__ == "__main__":
    main()
