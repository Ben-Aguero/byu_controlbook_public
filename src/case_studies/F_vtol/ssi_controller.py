# 3rd-party
import numpy as np

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design
from ..control.state_space_integral_control import StateSpaceIntegralController


class VTOLControllerSSI(ControllerBase):
    def __init__(self, use_single_system: bool = False):
        # tuning parameters
        if use_single_system:
            tr_h = 3.5
            zeta_h = 0.95
            tr_theta = 0.5
            zeta_theta = 0.9
            M = 10.0  # time scale separation between inner and outer loop
            tr_z = tr_theta * M
            zeta_z = 0.9
            integrator_pole_z = [-0.5]
            integrator_pole_h = [-2.0]
        else:
            tr_h = 2.5
            zeta_h = 0.95
            tr_theta = 0.3
            zeta_theta = 0.9
            M = 10.0  # time scale separation between inner and outer loop
            tr_z = tr_theta * M
            zeta_z = 0.9
            integrator_pole_z = [-1.0]
            integrator_pole_h = [-2.0]

        des_h_poles = utils_design.get_2nd_order_poles(tr_h, zeta_h)
        des_theta_poles = utils_design.get_2nd_order_poles(tr_theta, zeta_theta)
        des_z_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        des_poles_lon = np.hstack([des_h_poles, integrator_pole_h])
        des_poles_lat = np.hstack([des_theta_poles, des_z_poles, integrator_pole_z])
        des_poles = np.hstack([des_poles_lon, des_poles_lat])

        flag = not use_single_system
        if flag:
            print("Longitudinal gain matrices:")
        self.lon_ssi_ctrl = StateSpaceIntegralController(
            P.A_lon, P.B_lon, P.Cr_lon, des_poles_lon, P.ts, print_gains=flag
        )
        if flag:
            print("Lateral gain matrices:")
        self.lat_ssi_ctrl = StateSpaceIntegralController(
            P.A_lat, P.B_lat, P.Cr_lat, des_poles_lat, P.ts, print_gains=flag
        )
        if use_single_system:
            print("Combined (full) gain matrices:")
        self.full_ssi_ctrl = StateSpaceIntegralController(
            P.A, P.B, P.Cr, des_poles, P.ts, print_gains=use_single_system
        )

        self.x_lon_eq = P.x_lon_eq
        self.r_lon_eq = P.Cr_lon @ self.x_lon_eq
        self.x_lat_eq = P.x_lat_eq
        self.r_lat_eq = P.Cr_lat @ self.x_lat_eq
        self.x_eq = P.x_eq
        self.r_eq = P.Cr @ self.x_eq
        self.u_eq = P.u_eq
        self.use_single_system = use_single_system

    def update_with_state(self, r, x):
        if self.use_single_system:
            x_tilde = x - self.x_eq
            r_tilde = r - self.r_eq
            u_tilde = self.full_ssi_ctrl.update(r_tilde, x_tilde)
        else:
            x_lon = x[[1, 4]]
            r_lon = r[[1]]
            x_lon_tilde = x_lon - self.x_lon_eq
            r_lon_tilde = r_lon - self.r_lon_eq
            F_tilde = self.lon_ssi_ctrl.update(r_lon_tilde, x_lon_tilde)

            x_lat = x[[0, 2, 3, 5]]
            r_lat = r[[0]]
            x_lat_tilde = x_lat - self.x_lat_eq
            r_lat_tilde = r_lat - self.r_lat_eq
            tau_tilde = self.lat_ssi_ctrl.update(r_lat_tilde, x_lat_tilde)

            u_FT_tilde = np.hstack([F_tilde, tau_tilde])
            u_tilde = P.mixer @ u_FT_tilde

        u_unsat = u_tilde + self.u_eq
        u = self.saturate(u_unsat, u_max=P.fr_max, u_min=0.0)
        return u

    def update_with_measurement(self, r, y):
        raise NotImplementedError("This controller only uses state feedback.")
