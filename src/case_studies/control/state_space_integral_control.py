# 3rd-party
import numpy as np
import control as ctrl

# local (controlbook)
from .integration_filter import IntegrationArrayFilter
from .state_space_control import StateSpaceController


def augment_system(
    A: np.ndarray,
    B: np.ndarray,
    Cr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Augment the system matrices for integral control.
    """
    dim_state, dim_input = B.shape
    dim_ref = Cr.shape[0]
    A1 = np.block([[A, np.zeros((dim_state, dim_ref))], [-Cr, np.zeros((dim_ref, dim_ref))]])
    B1 = np.block([[B], [np.zeros((dim_ref, dim_input))]])
    return A1, B1


class StateSpaceIntegralController:
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Cr: np.ndarray,
        des_poles: np.ndarray,
        ts: float,
        antiwindup_vel_tol: float = float("inf"),
        print_gains: bool = False,
    ):
        dim_state, dim_input = B.shape
        dim_ref = Cr.shape[0]
        assert len(des_poles) == dim_state + dim_ref

        A1, B1 = augment_system(A, B, Cr)
        ctrl_mat = ctrl.ctrb(A1, B1)
        if np.linalg.matrix_rank(ctrl_mat) != len(A1):
            raise ValueError("System is not controllable.")

        self.K1 = ctrl.place(A1, B1, des_poles)
        self.K = self.K1[:, :-dim_ref]
        self.ki = self.K1[:, -dim_ref:]
        if print_gains:
            print(f"K1 = {self.K1}")

        self.Cr = Cr
        self.integrator = IntegrationArrayFilter(ts, dim_ref)
        self.antiwindup_vel_tol = antiwindup_vel_tol

    def update(self, r: np.ndarray, x: np.ndarray):
        error = r - self.Cr @ x
        n2 = len(x) // 2
        vel = np.abs(self.Cr[:, :n2] @ x[n2:])
        mask = np.abs(vel) < self.antiwindup_vel_tol
        error_integral = self.integrator.update(error * mask)

        separate_integrator = True
        if separate_integrator:
            u = -self.K @ x - self.ki @ error_integral
        else:
            x1 = np.hstack([x, error_integral])
            u = -self.K1 @ x1
        return u

    def add_anti_windup_saturation(
        self, u_sat: np.ndarray, u_unsat: np.ndarray
    ):
        if np.all(self.ki == 0.0):
            return
        self.integrator.add_anti_windup_saturation(self.ki, u_sat, u_unsat)


class StateSpaceIntegralController_v2:
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Cr: np.ndarray,
        des_poles: np.ndarray,
        ts: float,
        print_gains: bool = False,
    ):
        dim_state, dim_input = B.shape
        dim_ref = Cr.shape[0]
        assert len(des_poles) == dim_state + dim_ref

        A1 = np.block([[A, np.zeros((dim_state, dim_ref))], [-Cr, np.zeros((dim_ref, dim_ref))]])
        B1 = np.block([[B], [np.zeros((dim_ref, dim_input))]])
        self.Cr = Cr
        self.integrator = IntegrationArrayFilter(ts, dim_ref)

        ctrl_mat = ctrl.ctrb(A1, B1)
        if np.linalg.matrix_rank(ctrl_mat) != len(A1):
            raise ValueError("System is not controllable.")

        self.K1 = ctrl.place(A1, B1, des_poles)
        self.K = self.K1[:, :dim_state]
        self.ki = self.K1[:, dim_state:]
        if print_gains:
            print(f"K1 = {self.K1}")

    def update(self, r: np.ndarray, x: np.ndarray):
        error = r - self.Cr @ x
        separate_integrator = True
        error_integral = self.integrator.update(error)
        if separate_integrator:
            u = -self.K @ x - self.ki @ error_integral
        else:
            x1 = np.hstack([x, error_integral])
            u = -self.K1 @ x1
        return u

    def add_anti_windup_saturation(
        self, u_sat: np.ndarray, u_unsat: np.ndarray
    ):
        if not np.all(self.ki == 0.0):
            self.integrator.add_anti_windup_saturation(self.ki, u_sat, u_unsat)
