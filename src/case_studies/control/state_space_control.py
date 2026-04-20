# 3rd-party
import numpy as np
import control as ctrl

class StateSpaceController:
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Cr: np.ndarray,
        des_poles: np.ndarray,
        use_kr: bool = False,
        print_gains: bool = False,
    ):
        dim_state, dim_input = B.shape
        dim_ref = Cr.shape[0]
        # Ensure the dimensions match
        assert len(des_poles) == dim_state
        # verify controllability
        ctrl_mat = ctrl.ctrb(A, B)
        if np.linalg.matrix_rank(ctrl_mat) != dim_state:
            raise ValueError("System is not controllable.")
        # compute control gain from desired poles

        self.K = ctrl.place(A, B, des_poles)
        if print_gains:
            print(f"K =", self.K)
        if use_kr:
            A_cl = A - B @ self.K
            self.kr = -np.linalg.inv(Cr @ np.linalg.inv(A_cl) @ B)
            if print_gains:
                print(f"kr = {self.kr}")
        else:
            self.kr = np.zeros((dim_input, dim_ref))
    
    def update(self, r: np.ndarray, x: np.ndarray):
        u = -self.K @ x + self.kr @ r
        return u