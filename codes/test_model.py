import argparse

from mynn.data import load_mnist
from mynn.models import Model_MLP, Model_CNN
from mynn.runner import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset/MNIST")
    p.add_argument("--model", choices=["mlp", "cnn"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--channels", type=int, default=8)
    args = p.parse_args()

    _, _, te = load_mnist(args.data_dir)
    model = Model_MLP(hidden_dim=args.hidden) if args.model == "mlp" else Model_CNN(args.channels, args.hidden)
    model.load(args.checkpoint)
    loss, acc, _ = evaluate(model, te[0], te[1], batch_size=128)
    print(f"test_loss={loss:.4f}, test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
