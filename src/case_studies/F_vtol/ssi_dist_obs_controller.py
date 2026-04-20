# 3rd-party
import numpy as np

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design
from ..control.state_space_integral_control import StateSpaceIntegralController
from ..control.disturbance_observer import DisturbanceObserver


class VTOLControllerSSIDO(ControllerBase):
    def __init__(self, use_single_system: bool = False):
        if use_single_system:
            tr_h = 3.5
            zeta_h = 0.95
            tr_theta = 0.5
            zeta_theta = 0.9
            M = 10.0
            tr_z = tr_theta * M
            zeta_z = 0.9
            integrator_pole_z = [-0.5]
            integrator_pole_h = [-2.0]
        else:
            tr_h = 3.0
            zeta_h = 0.95
            tr_theta = 0.3
            zeta_theta = 0.9
            M = 10.0
            tr_z = tr_theta * M
            zeta_z = 0.9
            integrator_pole_z = [-1.5]
            integrator_pole_h = [-2.0]

        des_h_poles = utils_design.get_2nd_order_poles(tr_h, zeta_h)
        des_theta_poles = utils_design.get_2nd_order_poles(tr_theta, zeta_theta)
        des_z_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        des_poles_lon = np.hstack([des_h_poles, integrator_pole_h])
        des_poles_lat = np.hstack([des_theta_poles, des_z_poles, integrator_pole_z])
        des_poles = np.hstack([des_poles_lon, des_poles_lat])

        self.lon_ssi_ctrl = StateSpaceIntegralController(
            P.A_lon, P.B_lon, P.Cr_lon, des_poles_lon, P.ts
        )
        self.lat_ssi_ctrl = StateSpaceIntegralController(
            P.A_lat, P.B_lat, P.Cr_lat, des_poles_lat, P.ts
        )
        self.full_ssi_ctrl = StateSpaceIntegralController(
            P.A, P.B, P.Cr, des_poles, P.ts
        )

        self.x_lon_eq = P.x_lon_eq
        self.r_lon_eq = P.Cr_lon @ self.x_lon_eq
        self.x_lat_eq = P.x_lat_eq
        self.r_lat_eq = P.Cr_lat @ self.x_lat_eq
        self.x_eq = P.x_eq
        self.r_eq = P.Cr @ self.x_eq
        self.u_eq = P.u_eq

        M_obs = 10.0
        tr_z_obs = tr_z / M_obs
        zeta_z_obs = 0.9
        tr_theta_obs = tr_theta / M_obs
        zeta_theta_obs = 0.9
        tr_h_obs = tr_h / M_obs
        zeta_h_obs = 0.9
        disturbance_pole_z = [-5.0]
        disturbance_pole_h = [-5.0]

        obs_h_poles = utils_design.get_2nd_order_poles(tr_h_obs, zeta_h_obs)
        obs_theta_poles = utils_design.get_2nd_order_poles(tr_theta_obs, zeta_theta_obs)
        obs_z_poles = utils_design.get_2nd_order_poles(tr_z_obs, zeta_z_obs)
        obs_poles_lon = np.hstack((obs_h_poles, disturbance_pole_h))
        obs_poles_lat = np.hstack((obs_theta_poles, obs_z_poles, disturbance_pole_z))
        obs_poles = np.hstack([obs_poles_lon, obs_poles_lat])

        flag = not use_single_system
        if flag:
            print("Longitudinal observer gain matrices:")
        self.observer_lon = DisturbanceObserver(
            P.A_lon, P.B_lon, P.Cm_lon, obs_poles_lon, P.ts, print_gain=flag
        )
        if flag:
            print("Lateral observer gain matrices:")
        self.observer_lat = DisturbanceObserver(
            P.A_lat, P.B_lat, P.Cm_lat, obs_poles_lat, P.ts, print_gain=flag
        )
        if use_single_system:
            print("Combined (full) observer gain matrices:")
        self.observer_full = DisturbanceObserver(
            P.A, P.B, P.Cm, obs_poles, P.ts, print_gain=use_single_system
        )

        self.F_tilde_prev = np.zeros(1)
        self.tau_tilde_prev = np.zeros(1)
        self.u_tilde_prev = np.zeros_like(self.u_eq)
        self.use_single_system = use_single_system

    def update_with_state(self, r, x):
        raise NotImplementedError("This controller only uses measurement feedback.")

    def update_with_measurement(self, r, y):
        if self.use_single_system:
            y_tilde = y - P.Cm @ self.x_eq
            x2hat_tilde = self.observer_full.update(y_tilde, self.u_tilde_prev)
            dim_state = len(self.x_eq)
            xhat = x2hat_tilde[:dim_state] + self.x_eq
            dhat = x2hat_tilde[dim_state:]
        else:
            y_lon = y[[1]]
            y_lon_tilde = y_lon - P.Cm_lon @ self.x_lon_eq
            x2hat_lon_tilde = self.observer_lon.update(y_lon_tilde, self.F_tilde_prev)
            dim_state_lon = len(self.x_lon_eq)
            xhat_lon = x2hat_lon_tilde[:dim_state_lon] + self.x_lon_eq
            dhat_lon = x2hat_lon_tilde[dim_state_lon:]

            y_lat = y[[0, 2]]
            y_lat_tilde = y_lat - P.Cm_lat @ self.x_lat_eq
            dim_state_lat = len(self.x_lat_eq)
            x2hat_lat_tilde = self.observer_lat.update(y_lat_tilde, self.tau_tilde_prev)
            xhat_lat = x2hat_lat_tilde[:dim_state_lat] + self.x_lat_eq
            dhat_lat = x2hat_lat_tilde[dim_state_lat:]

            dhat = P.mixer @ np.hstack((dhat_lon, dhat_lat))
            xhat = np.empty(6)
            xhat[0] = xhat_lat[0]
            xhat[1] = xhat_lon[0]
            xhat[2] = xhat_lat[1]
            xhat[3] = xhat_lat[2]
            xhat[4] = xhat_lon[1]
            xhat[5] = xhat_lat[3]

        if self.use_single_system:
            x_tilde = xhat - self.x_eq
            r_tilde = r - self.r_eq
            u_tilde = self.full_ssi_ctrl.update(r_tilde, x_tilde)
        else:
            x_lon = xhat[[1, 4]]
            r_lon = r[[1]]
            x_lon_tilde = x_lon - self.x_lon_eq
            r_lon_tilde = r_lon - self.r_lon_eq
            F_tilde = self.lon_ssi_ctrl.update(r_lon_tilde, x_lon_tilde)

            x_lat = xhat[[0, 2, 3, 5]]
            r_lat = r[[0]]
            x_lat_tilde = x_lat - self.x_lat_eq
            r_lat_tilde = r_lat - self.r_lat_eq
            tau_tilde = self.lat_ssi_ctrl.update(r_lat_tilde, x_lat_tilde)

            u_FT_tilde = np.hstack([F_tilde, tau_tilde])
            u_tilde = P.mixer @ u_FT_tilde

        u_tilde = u_tilde - dhat
        u_unsat = u_tilde + self.u_eq
        u = self.saturate(u_unsat, u_max=P.fr_max, u_min=0.0)

        if self.use_single_system:
            self.full_ssi_ctrl.add_anti_windup_saturation(u, u_unsat)
        else:
            u_FT = P.unmixer @ u
            F = u_FT[[0]]
            tau = u_FT[[1]]
            u_FT_unsat = P.unmixer @ u_unsat
            F_unsat = u_FT_unsat[[0]]
            tau_unsat = u_FT_unsat[[1]]
            self.lon_ssi_ctrl.add_anti_windup_saturation(F, F_unsat)
            self.lat_ssi_ctrl.add_anti_windup_saturation(tau, tau_unsat)

        self.u_tilde_prev = u - self.u_eq
        u_FT = P.unmixer @ self.u_tilde_prev
        self.F_tilde_prev = u_FT[[0]]
        self.tau_tilde_prev = u_FT[[1]]
        return u, xhat, dhat
