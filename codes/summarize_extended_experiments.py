import json
import os

from draw_tools.simple_viz import save_bar_chart_svg, save_line_chart_svg


BASE = "saved_models"
FIGS = "figs"


def load_metrics(name):
    with open(os.path.join(BASE, name, "history.json"), "r", encoding="utf-8") as f:
        h = json.load(f)
    with open(os.path.join(BASE, name, "test_result.json"), "r", encoding="utf-8") as f:
        t = json.load(f)
    return {
        "best_val": float(h.get("best_val_acc", max(h["val_acc"]))),
        "test_acc": float(t["test_acc"]),
        "best_epoch": int(h.get("best_epoch", h["epoch"][h["val_acc"].index(max(h["val_acc"]))])),
    }


def save_group_bar(path, labels, values, title):
    save_bar_chart_svg(path, labels, {"test_acc": [v * 100 for v in values]}, title=title, y_label="test accuracy (%)")


def main():
    os.makedirs(FIGS, exist_ok=True)

    momentum = {
        "mu=0.8": load_metrics("c1_momentum_mu080")["test_acc"],
        "mu=0.9": load_metrics("c1_momentum_mu090")["test_acc"],
        "mu=0.95": load_metrics("c1_momentum_mu095")["test_acc"],
    }
    save_group_bar("figs/c1_momentum_sweep.svg", list(momentum.keys()), list(momentum.values()), "C1 Momentum sweep")

    lr = {
        "0.03": load_metrics("c1_lr_003")["test_acc"],
        "0.05": load_metrics("c1_lr_005")["test_acc"],
        "0.10": load_metrics("c1_lr_010")["test_acc"],
    }
    save_group_bar("figs/c1_lr_sweep.svg", list(lr.keys()), list(lr.values()), "C1 Learning rate sweep")

    sched = {
        "StepLR": load_metrics("c1_sched_step")["test_acc"],
        "MultiStep": load_metrics("c1_sched_multistep")["test_acc"],
        "ExpLR": load_metrics("c1_sched_exp")["test_acc"],
    }
    save_group_bar("figs/c1_scheduler_sweep.svg", list(sched.keys()), list(sched.values()), "C1 Scheduler comparison")

    l2 = {
        "1e-4": load_metrics("c2_l2_1e4")["test_acc"],
        "5e-4": load_metrics("c2_l2_5e4")["test_acc"],
        "1e-3": load_metrics("c2_l2_1e3")["test_acc"],
    }
    save_group_bar("figs/c2_l2_sweep.svg", list(l2.keys()), list(l2.values()), "C2 L2 sweep")

    dropout = {
        "0.10": load_metrics("c2_do_010")["test_acc"],
        "0.25": load_metrics("c2_do_025")["test_acc"],
        "0.40": load_metrics("c2_do_040")["test_acc"],
    }
    save_group_bar("figs/c2_dropout_sweep.svg", list(dropout.keys()), list(dropout.values()), "C2 Dropout sweep")

    early = {
        "patience=2": load_metrics("c2_es_p2")["test_acc"],
        "patience=3": load_metrics("c2_es_p3")["test_acc"],
    }
    save_group_bar("figs/c2_earlystop_sweep.svg", list(early.keys()), list(early.values()), "C2 Early stopping sweep")

    aug = {
        "trans1": load_metrics("c4_translate_1")["test_acc"],
        "trans2": load_metrics("c4_translate_2")["test_acc"],
        "trans3": load_metrics("c4_translate_3")["test_acc"],
        "rot5": load_metrics("c4_rotate_5")["test_acc"],
        "rot10": load_metrics("c4_rotate_10")["test_acc"],
        "rot15": load_metrics("c4_rotate_15")["test_acc"],
        "scale tight": load_metrics("c4_scale_tight")["test_acc"],
        "scale wide": load_metrics("c4_scale_wide")["test_acc"],
        "tr+rot": load_metrics("c4_tr_rot")["test_acc"],
    }
    save_group_bar("figs/c4_aug_sweep.svg", list(aug.keys()), list(aug.values()), "C4 Data augmentation sweep")

    robust_models = {
        "baseline": json.load(open(os.path.join(BASE, "cnn_sgd", "robustness_ext.json"), "r", encoding="utf-8")),
        "translate": json.load(open(os.path.join(BASE, "c4_translate_2", "robustness_ext.json"), "r", encoding="utf-8")),
        "rotate": json.load(open(os.path.join(BASE, "c4_rotate_10", "robustness_ext.json"), "r", encoding="utf-8")),
        "scale": json.load(open(os.path.join(BASE, "c4_scale_wide", "robustness_ext.json"), "r", encoding="utf-8")),
    }

    save_line_chart_svg(
        "figs/c5_translation_robustness.svg",
        [0, 1, 2, 3],
        {
            "baseline": [x["acc"] for x in robust_models["baseline"]["translation"]],
            "translate aug": [x["acc"] for x in robust_models["translate"]["translation"]],
            "rotate aug": [x["acc"] for x in robust_models["rotate"]["translation"]],
            "scale aug": [x["acc"] for x in robust_models["scale"]["translation"]],
        },
        title="C5 Translation robustness",
        x_label="shift (pixels)",
        y_label="accuracy",
    )
    save_line_chart_svg(
        "figs/c5_rotation_robustness.svg",
        [0, 5, 10, 15],
        {
            "baseline": [x["acc"] for x in robust_models["baseline"]["rotation"]],
            "translate aug": [x["acc"] for x in robust_models["translate"]["rotation"]],
            "rotate aug": [x["acc"] for x in robust_models["rotate"]["rotation"]],
            "scale aug": [x["acc"] for x in robust_models["scale"]["rotation"]],
        },
        title="C5 Rotation robustness",
        x_label="rotation angle (deg)",
        y_label="accuracy",
    )
    save_line_chart_svg(
        "figs/c5_scaling_robustness.svg",
        [0.90, 0.95, 1.00, 1.05, 1.10],
        {
            "baseline": [robust_models["baseline"]["scaling"][2]["acc"], robust_models["baseline"]["scaling"][1]["acc"], robust_models["baseline"]["scaling"][0]["acc"], robust_models["baseline"]["scaling"][3]["acc"], robust_models["baseline"]["scaling"][4]["acc"]],
            "translate aug": [robust_models["translate"]["scaling"][2]["acc"], robust_models["translate"]["scaling"][1]["acc"], robust_models["translate"]["scaling"][0]["acc"], robust_models["translate"]["scaling"][3]["acc"], robust_models["translate"]["scaling"][4]["acc"]],
            "rotate aug": [robust_models["rotate"]["scaling"][2]["acc"], robust_models["rotate"]["scaling"][1]["acc"], robust_models["rotate"]["scaling"][0]["acc"], robust_models["rotate"]["scaling"][3]["acc"], robust_models["rotate"]["scaling"][4]["acc"]],
            "scale aug": [robust_models["scale"]["scaling"][2]["acc"], robust_models["scale"]["scaling"][1]["acc"], robust_models["scale"]["scaling"][0]["acc"], robust_models["scale"]["scaling"][3]["acc"], robust_models["scale"]["scaling"][4]["acc"]],
        },
        title="C5 Scaling robustness",
        x_label="scale factor",
        y_label="accuracy",
    )
    save_line_chart_svg(
        "figs/c5_noise_robustness.svg",
        [0.0, 0.05, 0.10, 0.15, 0.20],
        {
            "baseline": [x["acc"] for x in robust_models["baseline"]["gaussian_noise"]],
            "translate aug": [x["acc"] for x in robust_models["translate"]["gaussian_noise"]],
            "rotate aug": [x["acc"] for x in robust_models["rotate"]["gaussian_noise"]],
            "scale aug": [x["acc"] for x in robust_models["scale"]["gaussian_noise"]],
        },
        title="C5 Gaussian noise robustness",
        x_label="sigma",
        y_label="accuracy",
    )

    summary = {
        "momentum": momentum,
        "learning_rate": lr,
        "scheduler": sched,
        "l2": l2,
        "dropout": dropout,
        "early_stopping": early,
        "augmentation": aug,
    }
    with open("figs/extended_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved extended experiment summaries to figs/")


if __name__ == "__main__":
    main()
