import json
import os
import subprocess
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n>>>", cmd)
    subprocess.check_call(cmd, shell=True, cwd=BASE_DIR)


def main():
    experiments = [
        # C1 Optimization: momentum sweep
        ("c1_momentum_mu080", "python test_train.py --model cnn --epochs 8 --lr 0.05 --optimizer momentum --momentum 0.8 --out_dir saved_models/c1_momentum_mu080"),
        ("c1_momentum_mu090", "python test_train.py --model cnn --epochs 8 --lr 0.05 --optimizer momentum --momentum 0.9 --out_dir saved_models/c1_momentum_mu090"),
        ("c1_momentum_mu095", "python test_train.py --model cnn --epochs 8 --lr 0.05 --optimizer momentum --momentum 0.95 --out_dir saved_models/c1_momentum_mu095"),
        # C1 Optimization: learning rate sweep
        ("c1_lr_003", "python test_train.py --model cnn --epochs 8 --lr 0.03 --optimizer sgd --out_dir saved_models/c1_lr_003"),
        ("c1_lr_005", "python test_train.py --model cnn --epochs 8 --lr 0.05 --optimizer sgd --out_dir saved_models/c1_lr_005"),
        ("c1_lr_010", "python test_train.py --model cnn --epochs 8 --lr 0.1 --optimizer sgd --out_dir saved_models/c1_lr_010"),
        # C1 Optimization: schedulers
        ("c1_sched_step", "python test_train.py --model cnn --epochs 8 --lr 0.1 --scheduler step --step_size 3 --gamma 0.5 --out_dir saved_models/c1_sched_step"),
        ("c1_sched_multistep", "python test_train.py --model cnn --epochs 8 --lr 0.1 --scheduler multistep --milestones 3,6 --gamma 0.5 --out_dir saved_models/c1_sched_multistep"),
        ("c1_sched_exp", "python test_train.py --model cnn --epochs 8 --lr 0.1 --scheduler exp --gamma 0.85 --out_dir saved_models/c1_sched_exp"),
        # C2 Regularization: L2
        ("c2_l2_1e4", "python test_train.py --model cnn --epochs 8 --lr 0.1 --weight_decay 0.0001 --out_dir saved_models/c2_l2_1e4"),
        ("c2_l2_5e4", "python test_train.py --model cnn --epochs 8 --lr 0.1 --weight_decay 0.0005 --out_dir saved_models/c2_l2_5e4"),
        ("c2_l2_1e3", "python test_train.py --model cnn --epochs 8 --lr 0.1 --weight_decay 0.001 --out_dir saved_models/c2_l2_1e3"),
        # C2 Regularization: dropout
        ("c2_do_010", "python test_train.py --model cnn --epochs 8 --lr 0.1 --dropout 0.1 --out_dir saved_models/c2_do_010"),
        ("c2_do_025", "python test_train.py --model cnn --epochs 8 --lr 0.1 --dropout 0.25 --out_dir saved_models/c2_do_025"),
        ("c2_do_040", "python test_train.py --model cnn --epochs 8 --lr 0.1 --dropout 0.4 --out_dir saved_models/c2_do_040"),
        # C2 Regularization: early stopping
        ("c2_es_p2", "python test_train.py --model cnn --epochs 15 --lr 0.1 --early_stopping_patience 2 --early_stopping_min_delta 0.0005 --out_dir saved_models/c2_es_p2"),
        ("c2_es_p3", "python test_train.py --model cnn --epochs 15 --lr 0.1 --early_stopping_patience 3 --early_stopping_min_delta 0.0005 --out_dir saved_models/c2_es_p3"),
        # C4 Data augmentation
        ("c4_translate_1", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation translate --aug_max_shift 1 --out_dir saved_models/c4_translate_1"),
        ("c4_translate_2", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation translate --aug_max_shift 2 --out_dir saved_models/c4_translate_2"),
        ("c4_translate_3", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation translate --aug_max_shift 3 --out_dir saved_models/c4_translate_3"),
        ("c4_rotate_5", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation rotate --aug_max_angle 5 --out_dir saved_models/c4_rotate_5"),
        ("c4_rotate_10", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation rotate --aug_max_angle 10 --out_dir saved_models/c4_rotate_10"),
        ("c4_rotate_15", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation rotate --aug_max_angle 15 --out_dir saved_models/c4_rotate_15"),
        ("c4_scale_tight", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation scale --aug_min_scale 0.95 --aug_max_scale 1.05 --out_dir saved_models/c4_scale_tight"),
        ("c4_scale_wide", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation scale --aug_min_scale 0.9 --aug_max_scale 1.1 --out_dir saved_models/c4_scale_wide"),
        ("c4_tr_rot", "python test_train.py --model cnn --epochs 8 --lr 0.1 --augmentation translate_rotate --aug_max_shift 2 --aug_max_angle 10 --out_dir saved_models/c4_tr_rot"),
    ]

    for _, cmd in experiments:
        run(cmd)

    robustness_cmds = [
        "python robustness_analysis.py --model cnn --checkpoint saved_models/cnn_sgd/model.pkl --out_json saved_models/cnn_sgd/robustness_ext.json",
        "python robustness_analysis.py --model cnn --checkpoint saved_models/c4_translate_2/model.pkl --out_json saved_models/c4_translate_2/robustness_ext.json",
        "python robustness_analysis.py --model cnn --checkpoint saved_models/c4_rotate_10/model.pkl --out_json saved_models/c4_rotate_10/robustness_ext.json",
        "python robustness_analysis.py --model cnn --checkpoint saved_models/c4_scale_wide/model.pkl --out_json saved_models/c4_scale_wide/robustness_ext.json",
    ]
    for cmd in robustness_cmds:
        run(cmd)


if __name__ == "__main__":
    main()
