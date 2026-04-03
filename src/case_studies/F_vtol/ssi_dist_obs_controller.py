# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class VTOLControllerSSIDO(ControllerBase):
    def __init__(self, separate_integrator=True):
        # tuning parameters
        tr_lat = 10.0     # lateral (z) rise time (s)
        tr_lon = 8.0      # longitudinal (h) rise time (s)
        zeta = 0.707
        integrator_poles = [-1.0, -0.5]  # [z integrator, h integrator]

        # augmented system: state = [x(6), ez, eh]
        A1 = np.block([[P.A, np.zeros((6, 2))], [-P.Cr, np.zeros((2, 2))]])
        B1 = np.vstack((P.B, np.zeros((2, 2))))

        # check controllability
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 8:
            raise ValueError("System not controllable")

        # compute control gains
        wn_lat = 2.2 / tr_lat
        wn_lon = 2.2 / tr_lon
        lat_poles = np.roots([1, 2 * zeta * wn_lat, wn_lat**2])
        lon_poles = np.roots([1, 2 * zeta * wn_lon, wn_lon**2])
        extra_lat = -2 * zeta * wn_lat
        extra_lon = -2 * zeta * wn_lon
        des_poles = np.hstack([lat_poles, lon_poles, extra_lat, extra_lon,
                                integrator_poles])

        self.K1 = cnt.place(A1, B1, des_poles)
        self.K  = self.K1[:, :6]   # 2x6
        self.ki = self.K1[:, 6:]   # 2x2

        # linearization point
        self.x_eq = P.x_eq.flatten()
        self.r_eq = P.Cr @ self.x_eq
        self.u_eq = P.u_eq.flatten()

        # integrator variables
        self.error_prev     = np.zeros(2)
        self.error_integral = np.zeros(2)
        self.separate_integrator = separate_integrator

        ####### OBSERVER DESIGN ########
        M_obs   = 5.0
        tr_lat_obs = tr_lat / M_obs
        tr_lon_obs = tr_lon / M_obs
        zeta_obs   = 0.707

        # observer uses the original (un-augmented) plant
        self.A2 = P.A
        self.B2 = P.B
        self.C2 = P.Cm

        # check observability
        if np.linalg.matrix_rank(cnt.ctrb(self.A2.T, self.C2.T)) != 6:
            raise ValueError("System not observable")

        # compute observer gain matrix
        wn_lat_obs = 2.2 / tr_lat_obs
        wn_lon_obs = 2.2 / tr_lon_obs
        lat_obs_poles = np.roots([1, 2 * zeta_obs * wn_lat_obs, wn_lat_obs**2])
        lon_obs_poles = np.roots([1, 2 * zeta_obs * wn_lon_obs, wn_lon_obs**2])
        extra_lat_obs = -2 * zeta_obs * wn_lat_obs
        extra_lon_obs = -2 * zeta_obs * wn_lon_obs
        obs_poles = np.hstack([lat_obs_poles, lon_obs_poles,
                                extra_lat_obs, extra_lon_obs])

        self.L2 = cnt.place(self.A2.T, self.C2.T, obs_poles).T
        print("L^T:", self.L2.T)

        # observer variables
        self.x2hat_tilde = np.zeros(6)
        self.u_prev = self.u_eq.copy()
        self.x2_eq  = self.x_eq.copy()

    def update_with_measurement(self, r, y):
        r = np.asarray(r).flatten()
        y = np.asarray(y).flatten()

        # update the observer with the measurement
        xhat = self.observer_rk4_step(y)

        # convert to tilde variables
        x_tilde = xhat - self.x_eq

        # integrate error
        error = r - P.Cr @ xhat
        self.error_integral += P.ts * (error + self.error_prev) / 2
        self.error_prev = error.copy()

        # compute feedback control
        if self.separate_integrator:
            u_FT_tilde = -self.K @ x_tilde - self.ki @ self.error_integral
        else:
            x1_tilde = np.hstack((x_tilde, self.error_integral))
            u_FT_tilde = -self.K1 @ x1_tilde

        # convert tilde [F, tau] → tilde [fr, fl], then add equilibrium
        u_FT_eq = P.unmixer @ self.u_eq
        u_FT    = u_FT_tilde + u_FT_eq
        u_unsat = P.mixer @ u_FT
        u = np.clip(u_unsat, 0.0, P.fr_max)

        # save for observer
        self.u_prev = u.copy()

        dhat = np.zeros(1)  # no disturbance estimate in F.13 (see F.14)
        return u, xhat, dhat

    def observer_f(self, x2hat, y):
        y_error   = y - self.C2 @ x2hat
        x2hat_tilde = x2hat - self.x2_eq
        u_tilde   = self.u_prev - self.u_eq
        x2hat_dot = self.A2 @ x2hat_tilde + self.B2 @ u_tilde + self.L2 @ y_error
        return x2hat_dot

    def observer_rk4_step(self, y):
        k1 = self.observer_f(self.x2hat_tilde, y)
        k2 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k1, y)
        k3 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k2, y)
        k4 = self.observer_f(self.x2hat_tilde + P.ts * k3, y)
        x2hat_tilde_dot = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        self.x2hat_tilde += x2hat_tilde_dot * P.ts

        xhat = self.x2hat_tilde + self.x2_eq
        return xhat.copy()