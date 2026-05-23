import os
import numpy as np

from .data import batches, accuracy, random_translate_batch, random_rotate_batch, random_scale_batch
from .metric import accuracy as metric_accuracy
from .op import MultiCrossEntropyLoss


def evaluate(model, X, y, batch_size=128):
    model.eval()
    loss_fn = MultiCrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_num = 0
    preds = []

    for xb, yb in batches(X, y, batch_size=batch_size, shuffle=False):
        logits = model(xb)
        batch_loss = loss_fn(logits, yb)
        batch_pred = np.argmax(logits, axis=1)
        total_loss += batch_loss * len(yb)
        total_correct += int((batch_pred == yb).sum())
        total_num += len(yb)
        preds.append(batch_pred)

    pred_all = np.concatenate(preds, axis=0)
    return total_loss / total_num, total_correct / total_num, pred_all


def train(
    model,
    optimizer,
    train_set,
    dev_set,
    num_epochs,
    batch_size,
    save_dir,
    scheduler=None,
    augmentation=None,
    augmentation_params=None,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
):
    os.makedirs(save_dir, exist_ok=True)
    loss_fn = MultiCrossEntropyLoss(model)
    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    train_X, train_y = train_set
    dev_X, dev_y = dev_set
    augmentation_params = augmentation_params or {}

    for epoch in range(1, num_epochs + 1):
        model.train()
        for xb, yb in batches(train_X, train_y, batch_size=batch_size, shuffle=True):
            if augmentation == "translate":
                xb = random_translate_batch(xb, max_shift=augmentation_params.get("max_shift", 2))
            elif augmentation == "rotate":
                xb = random_rotate_batch(xb, max_angle=augmentation_params.get("max_angle", 10.0))
            elif augmentation == "scale":
                xb = random_scale_batch(
                    xb,
                    min_scale=augmentation_params.get("min_scale", 0.9),
                    max_scale=augmentation_params.get("max_scale", 1.1),
                )
            elif augmentation == "translate_rotate":
                xb = random_translate_batch(xb, max_shift=augmentation_params.get("max_shift", 2))
                xb = random_rotate_batch(xb, max_angle=augmentation_params.get("max_angle", 10.0))
            logits = model(xb)
            loss_fn(logits, yb)
            loss_fn.backward()
            optimizer.step()
            model.clear_grads()

        train_loss, train_acc, _ = evaluate(model, train_X, train_y, batch_size=batch_size)
        val_loss, val_acc, _ = evaluate(model, dev_X, dev_y, batch_size=batch_size)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(float(optimizer.init_lr))

        print(
            f"epoch {epoch:02d}/{num_epochs} | "
            f"lr={optimizer.init_lr:.5f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc + early_stopping_min_delta:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_model(os.path.join(save_dir, "model.pkl"))
        else:
            epochs_without_improvement += 1

        if scheduler is not None:
            scheduler.step()

        if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
            print(f"early stopping triggered at epoch {epoch}, best epoch was {best_epoch}")
            break

    history["best_val_acc"] = best_val_acc
    history["best_epoch"] = best_epoch

    return history


class RunnerM:
    """
    Compatibility wrapper around the function-based training loop.
    """

    def __init__(self, model, optimizer, metric=None, loss_fn=None, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.metric = metric or accuracy
        self.loss_fn = loss_fn or MultiCrossEntropyLoss(model)
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []
        self.best_score = None

    def train(self, train_set, dev_set, **kwargs):
        history = train(
            self.model,
            self.optimizer,
            train_set,
            dev_set,
            kwargs.get("num_epochs", 1),
            self.batch_size,
            kwargs.get("save_dir", "best_model"),
            self.scheduler,
            kwargs.get("augmentation", None),
            kwargs.get("augmentation_params", None),
            kwargs.get("early_stopping_patience", None),
            kwargs.get("early_stopping_min_delta", 0.0),
        )
        self.train_scores = history["train_acc"]
        self.dev_scores = history["val_acc"]
        self.train_loss = history["train_loss"]
        self.dev_loss = history["val_loss"]
        self.best_score = max(self.dev_scores) if self.dev_scores else None

    def evaluate(self, data_set):
        X, y = data_set
        loss, score, _ = evaluate(self.model, X, y, self.batch_size)
        return score, loss

    def save_model(self, save_path):
        self.model.save_model(save_path)
