import os
import numpy as np
import torch
from torch import nn
from matterhorn_pytorch import snn


def two_layer_conv(in_channels: int, out_channels: int, tau_m: float = 2.0):
    return Tube(
        snn.Conv2d(
            in_channels = in_channels,
            out_channels = out_channels,
            kernel_size = 3,
            stride = 2,
            padding = 1
        ),
        snn.BatchNorm2d(
            num_features = out_channels
        ),
        snn.LIF(
            tau_m = tau_m,
            u_threshold = 1.0,
            u_rest = 0.0
        ),
        snn.Conv2d(
            in_channels = out_channels,
            out_channels = out_channels,
            kernel_size = 3,
            stride = 1,
            padding = 1
        ),
        snn.BatchNorm2d(
            num_features = out_channels
        ),
        snn.LIF(
            tau_m = tau_m,
            u_threshold = 1.0,
            u_rest = 0.0
        )
    )


class Tube(snn.Sequential):
    def __init__(self, *args) -> None:
        super().__init__(
            *args
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x is None:
            return None
        x = super().forward(x)
        return x


class TPP(snn.Module):
    def __init__(self, step: int = 2) -> None:
        super().__init__()
        self.step = step
        self.slices = []
        self.slice_len = 0


    def reset(self):
        self.slices = []
        self.slice_len = 0
        return super().reset()


    def forward_step(self, x: torch.Tensor) -> torch.Tensor:
        if x is not None:
            self.slices.append(x)
            self.slice_len += 1
        if self.slice_len < self.step:
            return None
        y = torch.stack(self.slices)
        self.reset()
        res = torch.sum(y, dim = 0)
        return res


    def forward_steps(self, x: torch.Tensor) -> torch.Tensor:
        if x is not None:
            self.slices.append(x)
            self.slice_len += x.shape[0]
        if self.slice_len < self.step:
            return None
        y = torch.cat(self.slices)
        self.slices = []
        self.slice_len = 0
        res = y[0::self.step] + y[1::self.step]
        if self.step > 2:
            for t in range(2, self.step):
                res += y[t::self.step]
        return res


class MovementAnalysis(snn.Module):
    def __init__(self, model_path: str, time_steps: int = 32, tpp: bool = True):
        super().__init__()
        self.time_steps = time_steps
        self.tpp = tpp
        self.encoder = snn.DirectEncoder()
        self.snn_model = snn.Sequential(
            two_layer_conv(
                in_channels = 2,
                out_channels = 32
            ),
            TPP() if self.tpp else snn.Identity(),
            two_layer_conv(
                in_channels = 32,
                out_channels = 64
            ),
            TPP() if self.tpp else snn.Identity(),
            two_layer_conv(
                in_channels = 64,
                out_channels = 128
            ),
            TPP() if self.tpp else snn.Identity(),
            two_layer_conv(
                in_channels = 128,
                out_channels = 256
            ),
        )
        self.decoder = snn.AvgSpikeDecoder().multi_step_mode_()
        self.ann_model = nn.Sequential(
            nn.AvgPool2d(4, 4),
            nn.Flatten(),
            nn.Linear(1024, 4)
        )
        fallback_snn_dict = self.snn_model.state_dict()
        fallback_ann_dict = self.ann_model.state_dict()
        custom_snn_dict = torch.load(os.path.join(model_path, "snn.pt"), map_location = torch.device("cpu"))
        custom_ann_dict = torch.load(os.path.join(model_path, "ann.pt"), map_location = torch.device("cpu"))
        merge = lambda f, c: {k: c[k] if k in c else f[k] for k in f}
        self.snn_model.load_state_dict(merge(fallback_snn_dict, custom_snn_dict))
        self.ann_model.load_state_dict(merge(fallback_ann_dict, custom_ann_dict))
        self.slices = []
        self.slice_len = 0


    def reset(self):
        self.slices = []
        self.slice_len = 0
        return super().reset()


    def forward_step(self, spike_train: torch.Tensor) -> torch.Tensor:
        y = self.snn_model(spike_train)
        if y is not None:
            res_prob = self.ann_model(y)
            return res_prob
        return torch.zeros(4).to(spike_train)


    def forward_steps(self, spike_train: torch.Tensor) -> torch.Tensor:
        x = self.encoder(spike_train)
        y = self.snn_model(x)
        y_steps = self.time_steps // (8 if self.tpp else 1)
        if y is not None:
            if self.slice_len >= y_steps:
                self.slices = self.slices[1:] + [y]
            else:
                self.slices.append(y)
                self.slice_len += y.shape[0]
        if self.slice_len >= y_steps:
            y = torch.cat(self.slices)
            event_tensor = self.decoder(y)
            res_prob = self.ann_model(event_tensor)
            return res_prob
        return torch.zeros(4).to(spike_train)