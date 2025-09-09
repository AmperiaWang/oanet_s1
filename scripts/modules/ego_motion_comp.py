import time
import numpy as np
from typing import Tuple
from numba import jit
from rich import print


@jit(nopython = True)
def calc_avg_ts(xy_indices: np.ndarray, event_xy: np.ndarray, event_t: np.ndarray) -> Tuple[np.ndarray]:
    """
    统计每个坐标的平均时间，返回统计后的量
    如：
        events = [
            [t_0, p_0, 1, 2],
            [t_1, p_1, 1, 3],
            [t_2, p_2, 1, 2],
            [t_3, p_3, 3, 4]
        ]
    则：
        xy_indices = [1 * W + 2, 1 * W + 3, 3 * W + 4]
        event_xy = [0, 1, 0, 2]
        event_t = [t_0, t_1, t_2, t_3]
    @params:
        xy_indices: np.ndarray 空间坐标，使用x * height + y来表示，形状为[p]，即经过排除重复之后的不同元素长度
        event_xy: np.ndarray 原来每个事件的x和y对应新的空间坐标的下标，形状为[n]
        event_t: np.ndarray 原来每个事件的时间戳，形状为[n]
    @return:
        normalized_ts: np.ndarray 各个事件对应的平均时间，形状为[n]
        t_global: float 总平均时间
    """
    normalized_ts = np.zeros((event_xy.shape[0]), dtype = np.float64)
    t_global = 0.0
    n = len(xy_indices)
    for n_0 in range(n):
        t_mean = np.mean(event_t[event_xy == n_0])
        normalized_ts[event_xy == n_0] = t_mean
        t_global += t_mean
    t_global /= max(n, 1)
    return normalized_ts, t_global


class AngVelRecorder:
    def __init__(self):
        self.last_t = time.time()
        self.dtype = np.float64


    def __call__(self, ang_vels: np.ndarray) -> Tuple[np.ndarray, float]:
        if not len(ang_vels):
            return np.array([0.0, 0.0, 1.0], dtype = np.float64), 0.0
        
        L, _ = ang_vels.shape
        ang_vels = ang_vels.copy()

        delta_t = (time.time() - self.last_t) / max(L, 1)
        self.last_t = time.time()

        th = ang_vels[:, 1:] * delta_t
        th_z, th_y, th_x = th.T
        
        Rx = np.zeros((L, 3, 3), dtype = self.dtype)
        Rx[:, 0, 0] = 1.0
        Rx[:, 1, 1] = Rx[:, 2, 2] = np.cos(th_x)
        Rx[:, 1, 2] = -np.sin(th_x)
        Rx[:, 2, 1] = np.sin(th_x)
        Ry = np.zeros((L, 3, 3), dtype = self.dtype) # [n, 3, 3]
        Ry[:, 0, 0] = Ry[:, 2, 2] = np.cos(th_y)
        Ry[:, 0, 2] = np.sin(th_y)
        Ry[:, 1, 1] = 1.0
        Ry[:, 2, 0] = -np.sin(th_y)
        Rz = np.zeros((L, 3, 3), dtype = self.dtype) # [n, 3, 3]
        Rz[:, 0, 0] = Rz[:, 1, 1] = np.cos(th_z)
        Rz[:, 0, 1] = -np.sin(th_z)
        Rz[:, 1, 0] = np.sin(th_z)
        Rz[:, 2, 2] = 1.0
        R_seq = Rz @ Ry @ Rx # [n, 3, 3]
        R = np.identity(3, dtype = self.dtype)
        for R_t in R_seq:
            R = R_t @ R
        k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        k_norm = np.linalg.norm(k) + 1e-9
        k = k / k_norm
        theta = np.arcsin(k_norm / 2.0)
        omega = (theta / delta_t) if delta_t > 0.0 else 0.0
        return k, omega


class ProjectionGlobe:
    def __init__(self, x: float, y: float, r: float):
        self.x = x
        self.y = y
        self.r = r
        self.dtype = np.float64


    def R(self, k: np.ndarray, theta: np.ndarray) -> np.ndarray:
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype = self.dtype)
        I = np.identity(3, dtype = self.dtype)
        R = np.einsum("mn,b->bmn", I, np.ones_like(theta)) + np.einsum("mn,b->bmn", K, np.sin(theta)) + np.einsum("mn,b->bmn", K @ K, 1.0 - np.cos(theta))
        return R


    def __call__(self, x_t: np.ndarray, y_t: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c_x, c_y = (self.x - 1) / 2, (self.y - 1) / 2
        x_t -= c_x
        y_t -= c_y
        z_t = np.full_like(x_t, self.r)

        ratio = self.r / ((x_t ** 2.0 + y_t ** 2.0 + self.r ** 2.0) ** 0.5)
        proj = (np.stack([x_t, y_t, z_t]) * ratio).T

        proj: np.ndarray = np.einsum("bmn,bn->bm", R, proj)

        ratio = np.abs(proj[:, 2] / self.r)
        ratio = np.maximum(ratio, np.full_like(ratio, 1e-9))
        proj = (proj.T / ratio).T

        x_0, y_0, z_0 = proj.T
        x_0, y_0 = np.round(x_0 + c_x), np.round(y_0 + c_y)
        valid = (x_0 >= 0) & (x_0 < self.x) & (y_0 >= 0) & (y_0 < self.y) & (np.sign(z_0) > 0)
        return x_0, y_0, valid


class EgoMotionComp:
    def __init__(self, a: float, b: float, shape: Tuple[int, int] = (800, 1280), r: float = 1758.38):
        self.a = a
        self.b = b
        self.shape = shape
        self.recorder = AngVelRecorder()
        self.globe = ProjectionGlobe(shape[1], shape[0], r)


    def __call__(self, events: np.ndarray, ang_vels: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Args:
            events (np.ndarray): 事件，形状为[n, 5]，列分别为[t_sec, t_nsec, p, y, x]
            K (np.ndarray): 旋转矩阵，形状为[n, 3, 3]
        Return:
            indices (np.ndarray): 被保留的事件索引
            values (np.ndarray): 每个事件的平均时间戳
            threshold (float): 当前阈值
        """
        if events is None:
            return None, self.b
        if not events.shape[0]:
            return events, self.b
        L, _ = events.shape
        events = events.copy()

        t, p, y_t, x_t = events.T
        t_min, t_max = np.min(t), np.max(t)

        dt = t - t_min
        k, omega = self.recorder(ang_vels)
        R = self.globe.R(k, dt * -omega)
        x_t, y_t, valid = self.globe(x_t, y_t, R)

        masked_indices = (y_t * self.shape[1] + x_t)[valid]
        unique_indices, idx_to_masked_events = np.unique(masked_indices, return_inverse = True)
        avg_ts, global_avg = calc_avg_ts(unique_indices, idx_to_masked_events, t[valid])
        normalized_ts = np.abs((avg_ts - global_avg) / (t_max - t_min)) if t_max > t_min else np.zeros_like(avg_ts)

        threshold = self.a * omega + self.b
        normalized_ts_events = np.zeros_like(t)
        normalized_ts_events[valid] = normalized_ts

        return normalized_ts_events, threshold