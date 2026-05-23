import json
import os
from pathlib import Path

from mynn.data import load_mnist
from mynn.models import Model_MLP, Model_CNN
from mynn.runner import evaluate


SAVE_DIR = Path("saved_models")


def build_model(args_dict):
    model_name = args_dict.get("model", "cnn")
    hidden = int(args_dict.get("hidden", 256))
    channels = int(args_dict.get("channels", 8))
    if model_name == "mlp":
        return Model_MLP(hidden_dim=hidden), model_name
    return Model_CNN(channels=channels, hidden_dim=hidden), model_name


def evaluate_dir(test_set, model_dir):
    result_path = model_dir / "test_result.json"
    model_path = model_dir / "model.pkl"
    if not result_path.exists() or not model_path.exists():
        return None

    with open(result_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    args_dict = payload.get("args", {})
    model, model_name = build_model(args_dict)
    model.load(str(model_path))
    loss, acc, _ = evaluate(model, test_set[0], test_set[1], batch_size=128)

    out = {
        "model": model_name,
        "checkpoint": "model.pkl",
        "test_loss": float(loss),
        "test_acc": float(acc),
    }
    with open(model_dir / "best_test_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    _, _, te = load_mnist("dataset/MNIST")
    summary = {}
    for child in sorted(SAVE_DIR.iterdir()):
        if not child.is_dir():
            continue
        result = evaluate_dir(te, child)
        if result is not None:
            summary[child.name] = result
            print(f"{child.name}: test_acc={result['test_acc']:.4f}")

    with open(SAVE_DIR / "best_checkpoint_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved best checkpoint summary")


if __name__ == "__main__":
    main()
