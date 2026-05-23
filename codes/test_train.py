import argparse
import json
import os

from mynn.data import load_mnist
from mynn.models import Model_MLP, Model_CNN
from mynn.optimizer import SGD, MomentGD
from mynn.runner import train, evaluate
from mynn.lr_scheduler import StepLR, MultiStepLR, ExponentialLR
from draw_tools.simple_viz import save_line_chart_svg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset/MNIST")
    p.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--optimizer", choices=["sgd", "momentum"], default="sgd")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--augmentation", choices=["none", "translate", "rotate", "scale", "translate_rotate"], default="none")
    p.add_argument("--aug_max_shift", type=int, default=2)
    p.add_argument("--aug_max_angle", type=float, default=10.0)
    p.add_argument("--aug_min_scale", type=float, default=0.9)
    p.add_argument("--aug_max_scale", type=float, default=1.1)
    p.add_argument("--scheduler", choices=["none", "step", "multistep", "exp"], default="none")
    p.add_argument("--step_size", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--milestones", type=str, default="3,6,8")
    p.add_argument("--early_stopping_patience", type=int, default=-1)
    p.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    p.add_argument("--out_dir", default=None)
    args = p.parse_args()

    out = args.out_dir or f"saved_models/{args.model}_{args.optimizer}_lr{args.lr}_do{args.dropout}"
    os.makedirs(out, exist_ok=True)
    os.makedirs("figs", exist_ok=True)

    tr, va, te = load_mnist(args.data_dir)
    if args.model == "mlp":
        model = Model_MLP(hidden_dim=args.hidden, dropout=args.dropout)
    else:
        model = Model_CNN(channels=args.channels, hidden_dim=args.hidden, dropout=args.dropout)

    if args.optimizer == "momentum":
        opt = MomentGD(args.lr, model, args.momentum, weight_decay=args.weight_decay)
    else:
        opt = SGD(args.lr, model, weight_decay=args.weight_decay)

    scheduler = None
    if args.scheduler == "step":
        scheduler = StepLR(opt, step_size=args.step_size, gamma=args.gamma)
    elif args.scheduler == "multistep":
        milestones = [int(x) for x in args.milestones.split(",") if x.strip()]
        scheduler = MultiStepLR(opt, milestones=milestones, gamma=args.gamma)
    elif args.scheduler == "exp":
        scheduler = ExponentialLR(opt, gamma=args.gamma)

    hist = train(
        model,
        opt,
        tr,
        va,
        args.epochs,
        args.batch_size,
        out,
        scheduler=scheduler,
        augmentation=None if args.augmentation == "none" else args.augmentation,
        augmentation_params={
            "max_shift": args.aug_max_shift,
            "max_angle": args.aug_max_angle,
            "min_scale": args.aug_min_scale,
            "max_scale": args.aug_max_scale,
        },
        early_stopping_patience=None if args.early_stopping_patience < 0 else args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )
    test_loss, test_acc, test_pred = evaluate(model, te[0], te[1], args.batch_size)
    model.save_model(os.path.join(out, "last_model.pkl"))

    with open(os.path.join(out, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    with open(os.path.join(out, "test_result.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"test_loss": test_loss, "test_acc": test_acc, "args": vars(args)},
            f,
            indent=2,
        )

    save_line_chart_svg(
        f"figs/{os.path.basename(out)}_learning_curve.svg",
        hist["epoch"],
        {"train": hist["train_acc"], "validation": hist["val_acc"]},
        title=f"{args.model.upper()} accuracy curve",
        x_label="epoch",
        y_label="accuracy",
    )
    save_line_chart_svg(
        f"figs/{os.path.basename(out)}_loss_curve.svg",
        hist["epoch"],
        {"train": hist["train_loss"], "validation": hist["val_loss"]},
        title=f"{args.model.upper()} loss curve",
        x_label="epoch",
        y_label="loss",
    )

    print(f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}; saved to {out}")


if __name__ == "__main__":
    main()
