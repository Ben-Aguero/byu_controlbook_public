# 3rd-party
import numpy as np
import control as ctrl


class Observer:
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Cm: np.ndarray,
        des_poles: np.ndarray,
        ts: float,
        print_gain: bool = False,
    ):
        dim_state = A.shape[0]
        dim_output = Cm.shape[0]
        assert len(des_poles) == dim_state

        # verify observability
        obs_mat = ctrl.obsv(A, Cm)
        if np.linalg.matrix_rank(obs_mat) != dim_state:
            raise ValueError("System is not observable.")

        # compute observer gain from desired poles
        self.L = ctrl.place(A.T, Cm.T, des_poles).T
        if print_gain:
            print(f"L = {self.L}")

        self.A = A
        self.B = B
        self.Cm = Cm
        self.ts = ts
        self.dim_state = dim_state
        self.xhat = np.zeros(dim_state)

    def update(self, y: np.ndarray, u: np.ndarray) -> np.ndarray:
        # prediction step
        xhat_minus = self.A @ self.xhat + self.B @ u

        # measurement update
        y_tilde = y - self.Cm @ self.xhat
        self.xhat = xhat_minus + self.L @ y_tilde

        return self.xhat