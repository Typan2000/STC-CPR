import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from data import batches, load_traffic_data, training_windows
from model import STCCPR


ROOT = Path(__file__).resolve().parent


def add_options(parser):
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-id", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--inspect-only", action="store_true")


def load_config(path, args):
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("seed", "epochs", "patience", "learning_rate"):
        override = getattr(args, key)
        if override is not None:
            config[key] = override
    if not 0 <= config["seed"] < 2**32:
        raise ValueError("Invalid random seed")
    for key in ("epochs", "patience", "batch_size", "learning_rate", "value_scale"):
        if not 0 < config[key] < math.inf:
            raise ValueError(f"{key} must be positive and finite")
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prepare_batch(batch, device):
    values = torch.from_numpy(batch).to(device)
    valid = torch.isfinite(values) & (values != 0)
    return torch.nan_to_num(values), valid.float()


def train_epoch(model, windows, graph, optimizer, config, device):
    model.train()
    losses = []
    for batch in batches(windows, config["batch_size"]):
        values, valid = prepare_batch(batch, device)
        b, _, n, _ = values.shape
        selected = torch.rand(b, n, device=device).topk(config["train_mask_count"], dim=1).indices
        keep = torch.ones(b, n, device=device)
        keep.scatter_(1, selected, 0.0)
        observed = valid * keep[:, None, :, None]
        target = values / config["value_scale"]

        optimizer.zero_grad(set_to_none=True)
        prediction = model(target * observed, *graph, observed)
        # Artificially hidden readings remain valid reconstruction targets.
        error = prediction - target.squeeze(-1)
        loss = (error.square() * valid.squeeze(-1)).sum() / valid.sum().clamp_min(1)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def evaluate(model, windows, graph, unknown, config, device):
    model.eval()
    scale = config["value_scale"]
    keep = torch.ones(1, 1, windows.shape[2], 1, device=device)
    keep[:, :, unknown, :] = 0
    absolute = squared = magnitude = count = 0.0
    for batch in batches(windows, config["batch_size"]):
        values, valid = prepare_batch(batch, device)
        observed = valid * keep
        prediction = model(values / scale * observed, *graph, observed) * scale
        target = values.squeeze(-1)
        mask = (valid * (1 - keep)).squeeze(-1)
        error = prediction - target
        absolute += (error.abs() * mask).sum().item()
        squared += (error.square() * mask).sum().item()
        magnitude += (target.abs() * mask).sum().item()
        count += mask.sum().item()
    if count == 0 or magnitude == 0:
        raise ValueError("Cannot compute metrics without valid target readings")
    return {
        "mae": absolute / count,
        "rmse": math.sqrt(squared / count),
        "mre": 100.0 * absolute / magnitude,
    }


def run(config, args, output_dir):
    split = args.split_id
    name = f"{config['dataset']}_r{config['unknown_ratio']}_split{split}_seed{config['seed']}"
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    set_seed(config["seed"])
    data = load_traffic_data(args.data_root, config, split)
    if not 0 < config["train_mask_count"] < data.train.shape[2]:
        raise ValueError("Invalid number of training sensors to hide")
    print(
        f"{name} | {device} | train={data.train.shape} val={data.val.shape} test={data.test.shape}",
        flush=True,
    )
    if args.inspect_only:
        return

    train = training_windows(data.train, config["batch_size"])
    model = STCCPR(config, data_root=args.data_root).to(device)
    train_graph = tuple(torch.from_numpy(a).to(device) for a in data.train_graph)
    eval_graph = tuple(torch.from_numpy(a).to(device) for a in data.eval_graph)
    unknown = data.unknown_nodes.tolist()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.8)

    folder = output_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    best_mae = math.inf
    best_epoch = 0
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        for epoch in range(1, config["epochs"] + 1):
            loss = train_epoch(model, train, train_graph, optimizer, config, device)
            scheduler.step()
            val = evaluate(model, data.val, eval_graph, unknown, config, device)
            line = (
                f"Epoch {epoch:03d} | loss={loss:.5f} | val MAE={val['mae']:.4f} "
                f"RMSE={val['rmse']:.4f} MRE={val['mre']:.2f}%"
            )
            print(line, file=log, flush=True)
            print(line, flush=True)
            if val["mae"] < best_mae:
                best_mae, best_epoch, best_val = val["mae"], epoch, val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= config["patience"]:
                break
        if not best_epoch:
            raise RuntimeError("No valid checkpoint")
        model.load_state_dict(best_state)
        summary = {
            "config": config,
            "split_id": split,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_val,
        }
        torch.save(dict(summary, model_state=best_state), folder / "best_model.pt")
        test = evaluate(model, data.test, eval_graph, unknown, config, device)
        summary["clean_test_metrics"] = test
        (folder / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        line = (
            f"Best epoch {best_epoch} | test MAE={test['mae']:.4f} "
            f"RMSE={test['rmse']:.4f} MRE={test['mre']:.2f}%"
        )
        print(line, file=log)
        print(line, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate STC-CPR.")
    add_options(parser)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pems08_50.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(load_config(args.config, args), args, args.output_dir)


if __name__ == "__main__":
    main()
