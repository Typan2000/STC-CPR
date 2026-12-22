from dataclasses import dataclass
from pathlib import Path

import numpy as np


DATASETS = ("pems04", "pems08", "metr", "pemsbay")


@dataclass
class TrafficData:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_graph: tuple[np.ndarray, np.ndarray]
    eval_graph: tuple[np.ndarray, np.ndarray]
    unknown_nodes: np.ndarray


def normalized_support(adjacency, sources=None):
    support = np.asarray(adjacency, dtype=np.float32).copy()
    support += np.eye(len(support), dtype=np.float32)
    if sources is not None:
        available = np.zeros(len(support), dtype=bool)
        available[sources] = True
        support[:, ~available] = 0
    degree = support.sum(axis=1, keepdims=True)
    return np.divide(support, degree, out=np.zeros_like(support), where=degree > 0)


def load_values(directory):
    if directory.name == "metr":
        values = np.load(directory / "node_values.npy", mmap_mode="r")
    else:
        with np.load(directory / f"{directory.name}.npz") as archive:
            values = archive["data"]
    if values.ndim == 2:
        values = values[..., None]
    return np.asarray(values[:, :, :1], dtype=np.float32)


def windows(values, length):
    if not 0 < length <= len(values):
        raise ValueError("Invalid window length")
    end = len(values) // length * length
    return values[:end].reshape(-1, length, values.shape[1], 1).copy()


def load_traffic_data(data_root, config, split_id):
    dataset, ratio = config["dataset"], config["unknown_ratio"]
    if dataset not in DATASETS or ratio not in (30, 50) or split_id not in range(5):
        raise ValueError("Invalid dataset, unknown ratio or split ID")
    directory = Path(data_root) / dataset
    values = load_values(directory)
    n = values.shape[1]
    with np.load(directory / f"testnode_{ratio}.npz") as archive:
        unknown = np.unique(archive[f"arr_{split_id}"].astype(np.int64))
    if not 0 < len(unknown) < n or unknown[0] < 0 or unknown[-1] >= n:
        raise ValueError("Invalid target sensor indices")
    known = np.setdiff1d(np.arange(n), unknown)
    adjacency = np.load(directory / "adjacency.npy")
    if adjacency.shape != (n, n) or not np.isfinite(adjacency).all() or (adjacency < 0).any():
        raise ValueError("Invalid road adjacency matrix")
    train_adj = adjacency[np.ix_(known, known)]

    # Use complete days for the chronological split.
    train_end = int(len(values) * 0.7 / 288) * 288
    val_end = int(len(values) * (0.7 + 0.1) / 288) * 288
    length = config["time_len"]
    return TrafficData(
        train=windows(values[:train_end, known], length),
        val=windows(values[train_end:val_end], length),
        test=windows(values[val_end:], length),
        train_graph=(normalized_support(train_adj), normalized_support(train_adj.T)),
        eval_graph=(normalized_support(adjacency, known), normalized_support(adjacency.T, known)),
        unknown_nodes=unknown,
    )


def training_windows(values, batch_size):
    padding = -len(values) % batch_size
    if padding:
        values = np.concatenate((values, np.repeat(values[-1:], padding, axis=0)))
    return values[np.random.permutation(len(values))]


def batches(values, batch_size):
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]
