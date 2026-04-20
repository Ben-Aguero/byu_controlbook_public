# 3rd-party
import numpy as np

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class RodMassControllerPID(ControllerBase):
    """
    PID controller for the rod-mass system.
    
    Can be used as PD controller (ki=0) or full PID controller.
    """

    def __init__(self, kp=0, kd=0, ki=0.):
        """
        Initialize PID controller with specified gains.
        
        Args:
            kp: Proportional gain
            kd: Derivative gain 
            ki: Integral gain
        """

        # TODO: initialize necessary variables for your controller here ...
        tr = 0.6
        zeta = 0.9
        self.ki = ki

        b0 = P.tf_num[-1]
        a1, a0 = P.tf_den[-2:]

        wn = 0.5 * np.pi / (tr * np.sqrt(1 - zeta**2))
        alpha0 = wn**2 
        alpha1 = 2 * zeta * wn
        self.kp = (alpha0 - a0) / b0
        self.kd = (alpha1 - a1) / b0
        print(f"{self.kp = :.3f}, {self.ki = :.3f}, {self.kd = :.3f}")

        self.tau_eq = P.tau_eq

        # variables for dirty derivative
        self.sigma = 0.05
        self.beta = (2 * self.sigma - P.ts) / (2 * self.sigma + P.ts)
        self.thetadot_hat = P.thetadot0  # estimated derivative of
        self.theta_prev = P.theta0

        # variables for integrator
        self.error_prev = 0.0
        self.error_integral = 0.0

    # TODO: implement functions needed for your controller here ...
    def update_with_measurement(self, r, y):
        theta = y[0]
        theta_ref = r[0]

        # dirty derivative to estimate thetadot
        theta_diff = (theta - self.theta_prev) / P.ts
        self.thetadot_hat = self.beta * self.thetadot_hat + (1 - self.beta) * theta_diff
        self.theta_prev = theta

        # compute input from partially estimated state
        xhat = np.array([theta, self.thetadot_hat])

        # integrate error
        error = theta_ref - theta
        if abs(self.thetadot_hat) < 0.08:  # anti-windup: only integrate if thetadot is small
            self.error_integral += P.ts * (error + self.error_prev) / 2
        self.error_prev = error

        # theta (modified) PID
        tau_tilde = self.kp * error + self.ki * self.error_integral - self.kd * self.thetadot_hat
        # Cancel out the specific gravity (cos) and spring (k1, k2) terms for THIS system
        tau_fl = P.m * P.g * P.ell * np.cos(theta) + P.k1 * theta + P.k2 * (theta**3) # feedback linearization term, got from equations of motion
        tau = tau_tilde + tau_fl
        u_unsat = np.array([tau])
        u = self.saturate(u_unsat, u_max=P.tau_max)

        return u, xhat


