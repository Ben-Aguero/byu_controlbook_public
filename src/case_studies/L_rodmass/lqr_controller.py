# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class RodMassLQRController(ControllerBase):
    """
    LQR-based state-space integral control with disturbance observer for rod-mass system.
    
    Uses:
    - LQR (Linear Quadratic Regulator) for optimal gain selection
    - Integral action for steady-state error elimination
    - Disturbance observer to estimate and reject constant disturbances
    """

    def __init__(self, separate_integrator=True):
        """
        Initialize LQR controller with tunable Q and R matrices.
        """
        # TODO: initialize necessary variables for your controller here ...
       # System Matrices
        m, ell, b, k1 = P.m, P.ell, P.b, P.k1
        self.A = np.array([[0.0, 1.0], [-k1 / (m * ell**2), -b / (m * ell**2)]])
        self.B = np.array([[0.0], [1.0 / (m * ell**2)]])
        self.Cr = np.array([[1.0, 0.0]])
        self.Cm = np.array([[1.0, 0.0]])
        
        # control tuning parameters (Tune Q and R here for Part 4.7)
        Q = np.diag([100.0, 1.0, 500.0])
        R = np.array([[1.0]])

        # augmented system
        A1 = np.block([[self.A, np.zeros((2, 1))], [-self.Cr, np.zeros(1)]])
        B1 = np.vstack((self.B, 0))

        # check controllability
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 3:
            raise ValueError("System not controllable")

        # compute control gains
        self.K1, *_ = cnt.lqr(A1, B1, Q, R)
        self.K = self.K1[:, :2]
        self.ki = self.K1[:, 2:]

        # Q, R matricies
        print(f"Part 4.7 Q Matrix:\n{Q}")
        print(f"Part 4.7 R Matrix: {R}")
        print(f"Part 4.7 LQR Poles: {np.linalg.eigvals(A1 - B1 @ self.K1)}")

        # linearization point
        self.x_eq = np.array([0.0, 0.0])
        self.r_eq = self.Cr @ self.x_eq
        self.x1_eq = np.hstack((self.x_eq, 0))

        # integrator variables
        self.error_prev = 0.0
        self.error_integral = 0.0
        self.separate_integrator = separate_integrator

        ####### OBSERVER DESIGN ########
        # observer tuning parameters (Make observer 5x faster than LQR poles)
        LQR_poles = np.linalg.eigvals(A1 - B1 @ self.K1)
        real_part = np.min(np.abs(np.real(LQR_poles)))
        
        tr_obs = 2.2 / (5.0 * real_part) 
        zeta_obs = 0.707
        disturbance_pole = [-1.0]

        # augmented system
        self.A2 = np.block([[self.A, self.B], [np.zeros((1, 3))]])
        self.B2 = np.block([[self.B], [np.zeros(1)]])
        self.C2 = np.block([self.Cm, np.zeros(1)])

        # check observability
        if np.linalg.matrix_rank(cnt.ctrb(self.A2.T, self.C2.T)) != 3:
            raise ValueError("System not observable")

        # compute observer gain matrix
        wn_obs = 2.2 / tr_obs
        obs_char_poly = [1, 2 * zeta_obs * wn_obs, wn_obs**2]
        obs_sys_poles = np.roots(obs_char_poly)
        obs_poles = np.hstack((obs_sys_poles, disturbance_pole))
        self.L2 = cnt.place(self.A2.T, self.C2.T, obs_poles).T
        print("L2^T:", self.L2.T)

        # observer variables
        self.x2hat_tilde = np.zeros(3)
        self.u_prev = np.zeros(1)
        self.x2_eq = np.hstack((self.x_eq, [0]))
    # TODO: implement functions needed for your controller here ...

    def update_with_state(self, r, x):
        # convert to linearization (tilde) variables
        x_tilde = x - self.x_eq

        # integrate error
        error = r - self.Cr @ x 
        self.error_integral += P.ts * (error + self.error_prev) / 2
        self.error_prev = error

        # compute feedback control
        if self.separate_integrator:
            u_tilde = -self.K @ x_tilde - self.ki @ np.array([self.error_integral])
        else:
            x1_tilde = np.hstack((x_tilde, self.error_integral))
            u_tilde = -self.K1 @ x1_tilde

        # convert back to original variables (feedback linearization)
        theta = x[0]
        u_fl = P.m * P.g * P.ell * np.cos(theta) + P.k1 * theta + P.k2 * (theta**3)
        u_unsat = u_tilde + u_fl
        
        # FIXED: Force the output into a strict 1D array of length 1
        u_array = np.array([float(np.ravel(u_unsat)[0])])
        u = self.saturate(u_array, u_max=P.tau_max)

        # save the previous control input for the observer
        self.u_prev = u
        return u

    def update_with_measurement(self, r, y):
        # update the observer with the measurement
        xhat, dhat = self.observer_rk4_step(y)

        # calculate full-state feedback control
        u_raw = self.update_with_state(r, xhat) - dhat
        
        # FIXED: Ensure the subtracted disturbance doesn't break the array shape
        u_array = np.array([float(np.ravel(u_raw)[0])])
        u = self.saturate(u_array, u_max=P.tau_max) 
        
        return u, xhat, dhat

    def observer_f(self, x2hat, y):
        y_error = y - self.C2 @ x2hat  
        x2hat_tilde = x2hat - self.x2_eq
        theta_hat = x2hat[0]
        u_fl = P.m * P.g * P.ell * np.cos(theta_hat) + P.k1 * theta_hat + P.k2 * (theta_hat**3)
        u_tilde = self.u_prev - u_fl
        x2hat_dot = self.A2 @ x2hat_tilde + self.B2 @ np.array([u_tilde[0]]) + self.L2 @ y_error
        return x2hat_dot

    def observer_rk4_step(self, y):
        k1 = self.observer_f(self.x2hat_tilde, y)
        k2 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k1, y)
        k3 = self.observer_f(self.x2hat_tilde + P.ts / 2 * k2, y)
        k4 = self.observer_f(self.x2hat_tilde + P.ts * k3, y)
        x2hat_tilde_dot = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        self.x2hat_tilde += x2hat_tilde_dot * P.ts

        # unpack estimated state and disturbance
        xhat_tilde = self.x2hat_tilde[:-1]
        xhat = xhat_tilde + self.x_eq
        dhat = self.x2hat_tilde[-1:]
        return xhat, dhat.copy()