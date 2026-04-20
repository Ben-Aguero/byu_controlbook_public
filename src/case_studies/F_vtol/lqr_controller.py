# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class VTOLSSIDOController(ControllerBase):
    def __init__(self, separate_integrator=True):
        # tuning parameters
        Q = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0])  # states + integrators
        R = np.diag([0.1, 0.1])  # for 2 inputs

        # define Cm and Cr if not in params
        if not hasattr(P, 'Cm'):
            P.Cm = np.array([[1, 0, 0, 0, 0, 0],
                             [0, 1, 0, 0, 0, 0],
                             [0, 0, 1, 0, 0, 0]])  # measure z, h, theta
        if not hasattr(P, 'Cr'):
            P.Cr = np.array([[1, 0, 0, 0, 0, 0],
                             [0, 1, 0, 0, 0, 0]])  # command z, h

        # augmented system for integrators
        A1 = np.block([[P.A, np.zeros((6, 2))], [-P.Cr, np.zeros((2, 2))]])
        B1 = np.vstack((P.B, np.zeros((2, 2))))

        # check controllability
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 8:
            raise ValueError("System not controllable")

        # compute gains
        self.K1, *_ = cnt.lqr(A1, B1, Q, R)
        self.K = self.K1[:, :6]
        self.ki = self.K1[:, 6:]
        if separate_integrator:
            print("K:", self.K)
            print("ki:", self.ki)
        else:
            print("K1:", self.K1)

        # linearization point
        self.x_eq = P.x_eq
        self.r_eq = P.Cr @ self.x_eq
        self.u_eq = P.u_eq

        # integrator variables
        self.error_prev = np.zeros(2)
        self.error_integral = np.zeros(2)
        self.separate_integrator = separate_integrator

        ####### OBSERVER DESIGN ########
        # observer tuning parameters
        tr_obs = 0.1
        zeta_obs = 0.707
        disturbance_poles = [-2.0, -2.0]

        # augmented system
        self.A2 = np.block([[P.A, P.B], [np.zeros((2, 8))]])
        self.B2 = np.block([[P.B], [np.zeros((2, 2))]])
        self.C2 = np.block([P.Cm, np.zeros((3, 2))])

        # check observability
        if np.linalg.matrix_rank(cnt.ctrb(self.A2.T, self.C2.T)) != 8:
            raise ValueError("System not observable")

        # compute observer gain matrix
        wn_obs = 2.2 / tr_obs
        obs_char_poly = [1, 2 * zeta_obs * wn_obs, wn_obs**2]
        obs_sys_poles = np.roots(obs_char_poly)
        obs_poles = np.concatenate([obs_sys_poles, obs_sys_poles, disturbance_poles])
        self.L2 = cnt.place(self.A2.T, self.C2.T, obs_poles).T
        print("L2^T:", self.L2.T)

        # observer variables
        self.x2hat_tilde = np.zeros(8)
        self.u_prev = np.zeros(2)
        self.x2_eq = np.hstack((self.x_eq, [0, 0]))

    def update_with_state(self, r, x):
        # convert to linearization (tilde) variables
        x_tilde = x - self.x_eq

        # integrate error
        error = r - P.Cr @ x
        self.error_integral += P.ts * (error + self.error_prev) / 2
        self.error_prev = error

        # compute feedback control
        if self.separate_integrator:
            u_tilde = -self.K @ x_tilde - self.ki @ self.error_integral
        else:
            x1_tilde = np.hstack((x_tilde, self.error_integral))
            u_tilde = -self.K1 @ x1_tilde

        # subtract off disturbance estimate
        dhat = self.x2hat_tilde[6:]
        u_tilde -= dhat

        # convert back to original variables (feedback linearization for gravity)
        h = x[1]
        u_fl = np.array([P.mass * P.g / 2, P.mass * P.g / 2])  # equilibrium forces
        u_unsat = u_tilde + u_fl
        u = self.saturate(u_unsat, u_max=np.array([P.force_max, P.force_max]))

        # save the previous control input for the observer
        self.u_prev = u
        return u

    def update_with_measurement(self, r, y):
        # update the observer with the measurement
        xhat, dhat = self.observer_rk4_step(y)

        # calculate full-state feedback control
        u = self.update_with_state(r, xhat) - dhat
        u = self.saturate(u, u_max=np.array([P.force_max, P.force_max]))
        return u, xhat, dhat

    def observer_f(self, x2hat, y):
        y_error = y - self.C2 @ x2hat
        x2hat_tilde = x2hat - self.x2_eq
        h = x2hat[1]
        u_fl = np.array([P.mass * P.g / 2, P.mass * P.g / 2])
        u_tilde = self.u_prev - u_fl
        x2hat_dot = self.A2 @ x2hat_tilde + self.B2 @ u_tilde + self.L2 @ y_error
        return x2hat_dot

    def observer_rk4_step(self, y):
        k1 = self.observer_f(self.x2hat_tilde, y)
        k2 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k1, y)
        k3 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k2, y)
        k4 = self.observer_f(self.x2hat_tilde + P.ts * k3, y)
        x2hat_tilde_dot = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        self.x2hat_tilde += x2hat_tilde_dot * P.ts

        # unpack estimated state and disturbance
        xhat_tilde = self.x2hat_tilde[:6]
        xhat = xhat_tilde + self.x_eq
        dhat = self.x2hat_tilde[6:]
        return xhat, dhat.copy()