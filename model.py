from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import normalized_support


class TemporalCompression(nn.Module):
    def __init__(self, time_steps, compression=4):
        super().__init__()
        if compression <= 0 or time_steps % compression:
            raise ValueError("time_steps must be divisible by positive compression")
        self.compression = compression
        coarse_steps = time_steps // compression
        self.coarse_embedding = nn.Parameter(torch.randn(coarse_steps, coarse_steps))
        initial = torch.zeros(time_steps, coarse_steps)
        initial[torch.arange(time_steps), torch.arange(time_steps) // compression] = 1
        self.upsampling = nn.Parameter(initial)

    def compress(self, x):
        b, c, k, t = x.shape
        return x.reshape(b, c, k, t // self.compression, self.compression).mean(-1)

    def forward(self, x):
        affinity = F.softmax(F.relu(self.coarse_embedding @ self.coarse_embedding.T), dim=-1)
        return x + torch.einsum("bckl,lw->bckw", x, affinity)

    def restore(self, x):
        return torch.einsum("bcks,ts->bckt", x, self.upsampling)


class PrototypeRouting(nn.Module):
    def __init__(self, channels: int, num_prototypes: int):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, channels))
        self.prototype_mix = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, num_prototypes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.gate(x), dim=1)
        expanded_weights = weights.unsqueeze(2)
        mass = weights.sum(dim=2).clamp_min(1e-6).unsqueeze(2)
        dynamic = (x.unsqueeze(1) * expanded_weights).sum(dim=3) / mass

        bases = self.prototypes[None, :, :, None].expand(x.size(0), -1, -1, x.size(3))
        mix = torch.sigmoid(self.prototype_mix)
        prototype_states = (1.0 - mix) * bases + mix * dynamic
        return (prototype_states.unsqueeze(3) * expanded_weights).sum(dim=1)


class SpatialCompression(nn.Module):
    def __init__(self, channels: int, time_steps: int, num_clusters: int):
        super().__init__()
        self.assignment = nn.Conv2d(channels * time_steps, num_clusters, kernel_size=1)

    def forward(self, features, embedded, mask):
        b, c, n, t = features.shape
        flat = features.permute(0, 1, 3, 2).reshape(b, c * t, n, 1)
        weights = self.assignment(flat).squeeze(-1).transpose(1, 2).softmax(-1)
        numerator = torch.einsum("bcnt,bnk->bckt", embedded * mask, weights)
        mass = torch.einsum("bcnt,bnk->bckt", mask, weights)
        return numerator / mass.clamp_min(1e-6), weights


class STCCPR(nn.Module):
    def __init__(self, config: dict, data_root=None):
        super().__init__()
        channels = config["embed_dim"]
        time_steps = config["time_len"]
        self.layers = config["layers"]

        self.input_embedding = nn.Conv2d(1, channels, kernel_size=1)
        self.local_encoder = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(),
        )
        self.local_residual = nn.Conv2d(channels, 1, kernel_size=1)
        self.spatial_compression = SpatialCompression(channels, time_steps, config["cluster_k"])
        self.prototype_routing = PrototypeRouting(channels, config["proto_m"])
        self.temporal_compression = TemporalCompression(
            time_steps, config.get("temporal_compression", 4)
        )
        self.spatial_projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.temporal_projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.skip_layers = nn.ModuleList(
            nn.Conv2d(channels, config["skip"], kernel_size=1) for _ in range(self.layers)
        )
        self.normalizations = nn.ModuleList(nn.BatchNorm2d(channels) for _ in range(self.layers))
        self.output_head = nn.Sequential(
            nn.Conv2d(config["skip"], config["end"], kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(config["end"], time_steps, kernel_size=1),
        )
        self.output_time = nn.Linear(self.layers * time_steps, 1)
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels + 3, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        nn.init.zeros_(self.local_residual.weight)
        nn.init.zeros_(self.local_residual.bias)
        nn.init.zeros_(self.output_time.weight)
        nn.init.zeros_(self.output_time.bias)

        data_root = (
            Path(data_root) if data_root is not None else Path(__file__).resolve().parent / "data"
        )
        adjacency = np.load(data_root / config["dataset"] / "adjacency.npy")
        for name, adj in [("full_f", adjacency), ("full_b", adjacency.T)]:
            self.register_buffer(name, torch.from_numpy(normalized_support(adj)), persistent=False)

    def _assignment_context(self, inputs, observed, base, coverage, f, b, context):
        # At inference a missing sensor can relay an estimate from a previous hop.
        if inputs.size(2) == self.full_f.size(0):
            f, b = self.full_f, self.full_b
        active = (coverage > 0) | observed.bool()
        signal = torch.where(observed.bool(), inputs, base)
        for _ in range(2):
            valid = active.to(inputs.dtype)
            yf, yb = self._propagate(f, signal), self._propagate(b, signal)
            cf, cb = self._propagate(f, valid), self._propagate(b, valid)
            new = (~active) & ((cf + cb) > 0)
            extra = torch.cat([yf, yb, cf, cb], dim=-1).permute(0, 3, 2, 1)
            context = torch.where(new.permute(0, 3, 2, 1), extra, context)
            signal = torch.where(new, (yf + yb) / (cf + cb).clamp_min(1e-6), signal)
            active = active | new
        return context

    @staticmethod
    def _check_adjacency(adjacency: torch.Tensor, num_nodes: int):
        if adjacency.shape != (num_nodes, num_nodes):
            raise ValueError(
                "Adjacency shape must match the input node dimension, got "
                f"{tuple(adjacency.shape)} and {num_nodes} nodes"
            )

    @staticmethod
    def _propagate(adjacency: torch.Tensor, values: torch.Tensor):
        return torch.einsum("nm,btmf->btnf", adjacency, values)

    def forward(
        self,
        inputs: torch.Tensor,
        forward_adjacency: torch.Tensor,
        backward_adjacency: torch.Tensor,
        observed_mask: torch.Tensor,
    ):
        self._check_adjacency(forward_adjacency, inputs.size(2))
        self._check_adjacency(backward_adjacency, inputs.size(2))
        if observed_mask.shape != inputs.shape:
            raise ValueError(
                "Observed mask and inputs must have the same shape, got "
                f"{tuple(observed_mask.shape)} and {tuple(inputs.shape)}"
            )

        forward_signal = self._propagate(forward_adjacency, inputs)
        backward_signal = self._propagate(backward_adjacency, inputs)
        forward_coverage = self._propagate(forward_adjacency, observed_mask)
        backward_coverage = self._propagate(backward_adjacency, observed_mask)
        total_coverage = forward_coverage + backward_coverage
        local_base = (forward_signal + backward_signal) / total_coverage.clamp_min(1e-6)
        local_context = torch.cat(
            [
                forward_signal,
                backward_signal,
                forward_coverage,
                backward_coverage,
            ],
            dim=-1,
        ).permute(0, 3, 2, 1)
        local_features = self.local_encoder(local_context)
        local_correction = self.local_residual(local_features)
        local_prediction = local_base.squeeze(-1) + local_correction.squeeze(1).permute(0, 2, 1)

        x = self.input_embedding(inputs.permute(0, 3, 2, 1))
        mask = observed_mask.permute(0, 3, 2, 1).to(x.dtype)
        context = self._assignment_context(
            inputs,
            observed_mask,
            local_base,
            total_coverage,
            forward_adjacency,
            backward_adjacency,
            local_context,
        )
        features = torch.where(mask.bool(), x, self.local_encoder(context))
        clusters, assignments = self.spatial_compression(features, x, mask)

        clusters = self.temporal_compression.compress(clusters)

        skip_features = []
        for skip_layer, normalization in zip(self.skip_layers, self.normalizations):
            residual = clusters
            clusters = self.prototype_routing(clusters)
            clusters = self.spatial_projection(clusters)
            clusters = self.temporal_compression(clusters)
            clusters = self.temporal_projection(clusters)
            skip_features.append(skip_layer(clusters))
            clusters = normalization(clusters + residual)

        skip_features = [self.temporal_compression.restore(h) for h in skip_features]
        hidden = F.relu(torch.cat(skip_features, dim=-1))
        hidden = torch.einsum("bckt,bnk->bcnt", hidden, assignments)
        global_correction = self.output_time(self.output_head(hidden)).squeeze(-1)
        global_map = global_correction.permute(0, 2, 1).unsqueeze(1)
        forward_coverage_map = forward_coverage.permute(0, 3, 2, 1)
        backward_coverage_map = backward_coverage.permute(0, 3, 2, 1)
        gate_input = torch.cat(
            [local_features, global_map, forward_coverage_map, backward_coverage_map], dim=1
        )
        fusion_gate = self.fusion_gate(gate_input).squeeze(1).permute(0, 2, 1)
        return local_prediction + fusion_gate * global_correction
