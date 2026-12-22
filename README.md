# STC-CPR

Traffic imputation at unobserved sensors on PEMS04, PEMS08, METR-LA and PEMS-BAY.

Use Python 3.10+ and a PyTorch build compatible with your device. Run these commands from this directory.

```bash
python -m pip install -r requirements.txt
python train.py --config configs/pems08_50.json --split-id 0 --seed 1
```

Run both target ratios on all four datasets with one partition and training seed.

```bash
python run_experiments.py --split-id 0 --seed 1
```

Use `--datasets pems04 pems08` and `--ratios 50` to select a subset. Use `--device cpu` to run on CPU or `--inspect-only` to check the data without training.

Each dataset and ratio has five fixed sensor partitions (`--split-id 0` through `4`). Some partitions were selected after performance comparisons. The training seed does not change the partitions. Target sensors are excluded from training. Validation MAE on the target sensors selects the checkpoint used for testing.

Single runs write a training log, checkpoint and metrics to `results/`. Batch runs write these files and a summary CSV to `runs/`.
