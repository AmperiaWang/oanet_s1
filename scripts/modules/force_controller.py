import numpy as np


class K:
    def __init__(self, th: int) -> None:
        self.th = th
        self.calc = lambda x, y: x / (1 + np.log(y + 1))
    

    def __call__(self, x: np.ndarray) -> float:
        counts = x[x > self.th]
        val = np.sqrt(np.sum(counts ** 2))
        ratio = x.shape[0]
        return self.calc(val, ratio)


class ForceFilter:
    def __init__(self, d: float, i: float, th: float) -> None:
        self.d = d
        self.i = i
        self.th = th
        self.current_force = np.zeros((3,), dtype = np.float32)


    def __call__(self, x: np.ndarray, k_i: float = 1.0) -> np.ndarray:
        res = np.zeros((4,), dtype = np.float32)
        self.current_force = (self.d ** (1.0 / 4.0)) * self.current_force

        direction = np.argmax(x)
        force_val = k_i * self.i
        if direction == 0:
            self.current_force += np.array([0, force_val, 0], dtype = np.float32)
        elif direction == 1:
            self.current_force += np.array([0, -force_val, 0], dtype = np.float32)
        elif direction == 2:
            self.current_force += np.array([0, 0, force_val], dtype = np.float32)
        elif direction == 3:
            pass

        size = np.linalg.norm(self.current_force)
        if size >= self.th:
            res[0] = 1.0
            res[1:] = self.current_force.copy() / size
            self.current_force = np.zeros((3,), dtype = np.float32)
        
        return res