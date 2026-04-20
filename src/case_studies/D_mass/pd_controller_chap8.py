# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common
import case_studies.D_mass.params as P


class MassControllerPD(common.ControllerBase):
    def __init__(self, use_feedback_linearization: bool = False):
        # tuning parameters
        tr = 0.8  # original (part a)
        tr = 0.48  # tuned to saturate for single time step (part b)
        zeta = 0.707

        # system parameters
        b0 = P.tf_num[-1]
        a1, a0 = P.tf_den[-2:]

        # find gains
        wn = 2.2 / tr
        alpha0 = wn**2
        alpha1 = 2 * zeta * wn
        self.kp = (alpha0 - a0) / b0
        self.kd = (alpha1 - a1) / b0
        print(f"{self.kp = :.2f}, {self.kd = :.3f}")

        self.force_eq = 0.0  # no equilibrium force
        self.use_feedback_linearization = use_feedback_linearization

    def update_with_state(self, r, x):
        # unpack references and states
        z_ref = r[0]
        z, zdot = x

        # z (modified) PD
        error = z_ref - z
        F_tilde = self.kp * error - self.kd * zdot

        if self.use_feedback_linearization:
            F_fl = 0.0  # no feedback linearization for mass
            F = F_tilde + F_fl
        else:  # use equilibrium (Jacobian linearization)
            F = F_tilde + self.force_eq

        u_unsat = np.array([F])
        u = self.saturate(u_unsat, u_max=P.force_max)
        return u