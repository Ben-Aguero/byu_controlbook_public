# 3rd-party
import numpy as np


class IntegrationArrayFilter:
    def __init__(self, ts: float, dim: int):
        self.ts = ts
        self.dim = dim
        self.integral = np.zeros((dim, 1))
        self.error_prev = np.zeros((dim, 1))

    def update(self, error: np.ndarray) -> np.ndarray:
        error_col = np.asarray(error).reshape(self.dim, 1)
        self.integral += self.ts * (error_col + self.error_prev) / 2.0
        self.error_prev = error_col
        return self.integral

    def add_anti_windup_saturation(
        self,
        ki: np.ndarray,
        u_sat: np.ndarray,
        u_unsat: np.ndarray,
    ):
        u_sat_col = np.asarray(u_sat).reshape(-1, 1)
        u_unsat_col = np.asarray(u_unsat).reshape(-1, 1)
        delta = u_sat_col - u_unsat_col
        if np.allclose(delta, 0.0):
            return
        ki_pinv = np.linalg.pinv(ki)
        self.integral += ki_pinv @ delta
