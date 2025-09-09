import numpy as np
import torch
from numba import jit
from typing import Tuple
from utils.global_utils import *


def events_5col_to_4col(events: np.ndarray) -> np.ndarray:
    dtype = np.float64
    if events.ndim != 2:
        return np.zeros((0, 4), dtype = dtype)
    N, _ = events.shape
    res = np.zeros((N, 4), dtype = dtype)
    res[:, 0] = events[:, 0].astype(dtype) + events[:, 1].astype(dtype) * 1e-9
    res[:, 1:] = events[:, 2:].astype(dtype)
    return res


def events_4col_to_5col(events: np.ndarray) -> np.ndarray:
    dtype = np.uint32
    if events.ndim != 2:
        return np.zeros((0, 5), dtype = dtype)
    N, _ = events.shape
    res = np.zeros((N, 5), dtype = dtype)
    res[:, 0] = secs(events[:, 0]).astype(dtype)
    res[:, 1] = nsecs(events[:, 0]).astype(dtype)
    res[:, 2:] = events[:, 1:].astype(dtype)
    return res


@torch.jit.script
def events_2_tensor(event_seq: torch.Tensor, shape: Tuple[int, int, int, int] = (1, 2, 128, 128), count: bool = True) -> torch.Tensor:
    if shape is None:
        shape = tuple([int(torch.max(event_seq[:, idx])) for idx in range(event_seq.shape[1])])
    assert event_seq.ndim == 2, "Need 2D input for the event sequence. %dD found." % (event_seq.ndim,)
    seq_len, ndim = event_seq.shape
    assert len(shape) == ndim, "The dimensions(columns) of event sequence aren't match. %d needed and %d received." % (len(shape), ndim)
    spike_train = torch.zeros(shape)
    if not seq_len:
        return spike_train
    indices = torch.zeros(seq_len)
    t_min, t_max = event_seq[:, 0].min(), event_seq[:, 0].max()
    t_norm = (event_seq[:, 0] - t_min) / (t_max - t_min + 1e-6)
    event_seq[:, 0] = (t_norm * (shape[0] - 1))
    for dim in range(ndim):
        indices = (indices + event_seq[:, dim].long()) * (shape[dim + 1] if dim < ndim - 1 else 1)
    indices = indices.long()
    if count:
        spike_train.view(-1).scatter_add_(0, indices, torch.ones_like(indices).to(spike_train))
    else:
        spike_train.view(-1).scatter_(0, indices, torch.ones_like(indices).to(spike_train))
    return spike_train