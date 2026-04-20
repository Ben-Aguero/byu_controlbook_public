# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class RodMassSSIController(ControllerBase):
    """
    State-space integral control for rod-mass system. 
    
    Uses:
    - Full state feedback with integral action
    - No observer (this is for Part 4.1-4.2 of practice final)
    """

    def __init__(self, separate_integrator=True):
        """
        Initialize controller with pole placement design.
        
        """

        # TODO: initialize necessary variables for your controller here ...
        
        # System Matrices (Define these here so they work for any system)
        m, ell, b, k1 = P.m, P.ell, P.b, P.k1
        self.A = np.array([[0.0, 1.0], [-k1 / (m * ell**2), -b / (m * ell**2)]])
        self.B = np.array([[0.0], [1.0 / (m * ell**2)]])
        self.Cr = np.array([[1.0, 0.0]])
        self.Cm = np.array([[1.0, 0.0]])
        
        # tuning parameters (From Part 3 & 4.1)
        tr = 0.6
        zeta = 0.9
        integrator_pole = [-10.0]

        # augmented system
        A1 = np.block([[self.A, np.zeros((2, 1))], [-self.Cr, np.zeros(1)]])
        B1 = np.vstack((self.B, 0))

        # check controllability
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 3:
            raise ValueError("System not controllable")

        # compute gains
        wn = 0.5 * np.pi / (tr * np.sqrt(1 - zeta**2)) 
        des_char_poly = [1, 2 * zeta * wn, wn**2]
        des_sys_poles = np.roots(des_char_poly)
        des_poles = np.hstack((des_sys_poles, integrator_pole))
        self.K1 = cnt.place(A1, B1, des_poles)
        self.K = self.K1[:, :2]
        self.ki = self.K1[:, 2:]
        print("des_poles:", des_poles)
        print("K1:", self.K1)
        print("K:", self.K)
        print("ki:", self.ki)

        # linearization point
        self.x_eq = np.array([0.0, 0.0]) # Equilibrium at 0
        self.r_eq = self.Cr @ self.x_eq
        self.x1_eq = np.hstack((self.x_eq, 0))

        # dirty derivative variables
        sigma = 0.05  # cutoff freq for dirty derivative
        self.beta = (2 * sigma - P.ts) / (2 * sigma + P.ts)
        self.thetadot_hat = P.thetadot0
        self.theta_prev = P.theta0

        # integrator variables
        self.error_prev = 0.0
        self.error_integral = 0.0
        self.separate_integrator = separate_integrator

    # TODO: implement functions needed for your controller here ...
    def update_with_state(self, r, x):
        # convert to linearization (tilde) variables
        x_tilde = x - self.x_eq

        # integrate error
        error = r - self.Cr @ x  # can also use tilde vars (eq subtracts out)
        self.error_integral += P.ts * (error + self.error_prev) / 2
        self.error_prev = error

        # compute feedback control
        if self.separate_integrator:
            u_tilde = -self.K @ x_tilde - self.ki @ np.array([self.error_integral])
        else:
            x1_tilde = np.hstack((x_tilde, self.error_integral))
            u_tilde = -self.K1 @ x1_tilde

        # convert back to original variables (feedback linearization for RodMass system)
        theta = x[0]
        u_fl = P.m * P.g * P.ell * np.cos(theta) + P.k1 * theta + P.k2 * (theta**3)
        u_unsat = u_tilde + u_fl
        
        u_array = np.array([float(np.ravel(u_unsat)[0])])
        u = self.saturate(u_array, u_max=P.tau_max)
        
        return u