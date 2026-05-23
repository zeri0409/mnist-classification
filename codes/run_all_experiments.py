"""Run the required fair comparison and two additional directions.
Default paths match the teacher-provided codes tree.
"""
import os, subprocess, sys
cmds = [
    'python test_train.py --model mlp --optimizer sgd --epochs 10 --lr 0.1 --out_dir saved_models/mlp_sgd',
    'python test_train.py --model cnn --optimizer sgd --epochs 10 --lr 0.1 --out_dir saved_models/cnn_sgd',
    'python test_train.py --model cnn --optimizer momentum --epochs 10 --lr 0.05 --out_dir saved_models/cnn_momentum',
    'python error_analysis.py --model cnn --checkpoint saved_models/cnn_sgd/model.pkl --out_prefix figs/cnn_sgd',
]
for c in cmds:
    print('\n>>>', c); subprocess.check_call(c, shell=True)
