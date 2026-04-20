# 3rd-party
import numpy as np

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design
from ..control.state_space_integral_control import StateSpaceIntegralController
from ..control.disturbance_observer import DisturbanceObserver


class MassSSIDOController(ControllerBase):
    def __init__(self):
        # controller design parameters
        tr_z = 1.0
        zeta_z = 0.707
        integrator_poles = [-2.0]

        # create controller
        sys_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        des_poles = np.hstack([sys_poles, integrator_poles])
        self.ssi_ctrl = StateSpaceIntegralController(P.A, P.B, P.Cr, des_poles, P.ts)

        # observer design parameters
        tr_z_obs = tr_z / 10
        zeta_z_obs = 0.9
        disturbance_poles = [-1.0]

        # create observer
        obs_sys_poles = utils_design.get_2nd_order_poles(tr_z_obs, zeta_z_obs)
        obs_poles = np.hstack([obs_sys_poles, disturbance_poles])
        self.d_observer = DisturbanceObserver(P.A, P.B, P.Cm, obs_poles, P.ts)

        # save linearized system information
        self.x_eq = P.x_eq
        self.r_eq = P.Cr @ self.x_eq
        self.y_eq = P.Cm @ self.x_eq
        self.u_eq = P.u_eq
        self.u_tilde_prev = np.zeros_like(self.u_eq)

    def update_with_state(self, r, x):
        raise NotImplementedError("This controller only uses measurement feedback.")

    def update_with_measurement(self, r, y):
        # update the observer with the measurement
        y_tilde = y - self.y_eq
        x2hat_tilde = self.d_observer.update(y_tilde, self.u_tilde_prev)

        # unpack the state and disturbance estimates
        dim_state = len(self.x_eq)
        xhat = x2hat_tilde[:dim_state] + self.x_eq
        dhat = x2hat_tilde[dim_state:]

        # calculate full-state feedback control
        x_tilde = xhat - self.x_eq
        r_tilde = r - self.r_eq
        u_tilde = self.ssi_ctrl.update(r_tilde, x_tilde)

        # compensate for estimated disturbance
        u_tilde = u_tilde - dhat
        u_unsat = u_tilde + self.u_eq
        u = self.saturate(u_unsat, u_max=P.force_max)

        # does not saturate, so anti-windup doesn't actually do anything
        self.ssi_ctrl.add_anti_windup_saturation(u, u_unsat)

        # save the previous control input for the observer
        self.u_tilde_prev = u - self.u_eq
        return u, xhat, dhat
