# MNIST from Scratch with NumPy

NumPy-only implementation for MNIST classification in the course project.

## Included

- MLP baseline
- CNN baseline
- Optimization experiments
- Regularization experiments
- Data augmentation and robustness scripts

## Main Files

- `codes/mynn/`: core operators, models, optimizer, scheduler, runner
- `codes/test_train.py`: train MLP or CNN
- `codes/test_model.py`: evaluate a saved checkpoint
- `codes/run_extended_experiments.py`: run Part C experiments

## Run

```bash
python codes/test_train.py --model mlp --optimizer sgd --epochs 10 --lr 0.1 --out_dir codes/saved_models/mlp_sgd
python codes/test_train.py --model cnn --optimizer sgd --epochs 10 --lr 0.1 --out_dir codes/saved_models/cnn_sgd
```

## Notes

- Dataset path: `codes/dataset/MNIST/`
