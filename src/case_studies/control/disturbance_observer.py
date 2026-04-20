# 3rd-party
import numpy as np

# local (controlbook)
from .observer import Observer


class DisturbanceObserver(Observer):
    @staticmethod
    def augment_system(
        A: np.ndarray,
        B: np.ndarray,
        Cm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Augment the system matrices for disturbance observer.
        Adds disturbance states to create augmented system:
        x2 = [x; d] where d is the input disturbance
        Args:
            A: State matrix
            B: Input matrix
            Cm: Measurement matrix
        Returns:
            Tuple of (A2, B2, C2) augmented matrices
        """
        dim_state, dim_input = B.shape
        dim_output = Cm.shape[0]
        A2 = np.block(
            [
                [A, B],
                [np.zeros((dim_input, dim_state)), np.zeros((dim_input, dim_input))],
            ]
        )
        B2 = np.block([[B], [np.zeros((dim_input, dim_input))]])
        C2 = np.block([Cm, np.zeros((dim_output, dim_input))])
        return A2, B2, C2

    # def update(
    #     self, y: np.ndarray, u: np.ndarray
    # ) -> tuple[np.ndarray, np.ndarray]:
    #     x2hat = super().update(y)
    #     xhat = x2hat[: self.dim_state]
    #     dhat = x2hat[self.dim_state :]
    #     return xhat, dhat
