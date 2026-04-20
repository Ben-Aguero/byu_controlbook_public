# 3rd-party
import numpy as np

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design
from ..control.state_space_integral_control import StateSpaceIntegralController


class MassSSIController(ControllerBase):
    def __init__(self):
        # tuning parameters
        tr_z = 2.5
        zeta_z = 0.95
        integrator_poles = [-1.2]

        # create controller
        sys_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        des_poles = np.hstack([sys_poles, integrator_poles])
        self.ssi_ctrl = StateSpaceIntegralController(
            P.A, P.B, P.Cr, des_poles, P.ts, print_gains=True
        )

        # linearization point
        self.x_eq = P.x_eq
        self.r_eq = P.Cr @ self.x_eq
        self.u_eq = P.u_eq

    def update_with_state(self, r, x):
        x_tilde = x - self.x_eq
        r_tilde = r - self.r_eq
        u_tilde = self.ssi_ctrl.update(r_tilde, x_tilde)
        u_unsat = u_tilde + self.u_eq
        u = self.saturate(u_unsat, u_max=P.force_max)
        self.ssi_ctrl.add_anti_windup_saturation(u, u_unsat)
        return u

    def update_with_measurement(self, r, y):
        raise NotImplementedError("This controller only uses state feedback.")
