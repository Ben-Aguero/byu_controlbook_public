# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class MassSSIDOController(ControllerBase):
    """
    D.14 — Observer-based state feedback with integrator and disturbance observer
    for the mass-spring-damper system.

    Uses a full Luenberger observer to estimate x = (z, zdot)^T and disturbance d 
    from the measured output y = z, then feeds the estimate into the state
    feedback + integrator controller to reject the input disturbance.
    """

    def __init__(self):
        # ------------------------------------------------------------------ #
        # Controller design  (same as D.12)
        # ------------------------------------------------------------------ #
        tr = 2.0          # rise time (s) from D.8
        zeta = 0.707
        integrator_pole = [-5.0]

        # Augmented plant for state feedback + integrator
        #   x1 = [z, zdot, e_integral]^T
        A1 = np.block([[P.A, np.zeros((2, 1))],
                       [-P.Cr, np.zeros(1)]])
        B1 = np.vstack((P.B, 0))

        # Verify controllability of augmented system
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 3:
            raise ValueError("Augmented system not controllable")

        # Desired closed-loop poles
        wn = 2.2 / tr                                   # assumes zeta = 0.707
        des_char_poly = [1, 2 * zeta * wn, wn ** 2]
        des_sys_poles = np.roots(des_char_poly)
        des_poles = np.hstack((des_sys_poles, integrator_pole))

        K1 = cnt.place(A1, B1, des_poles)
        self.K  = K1[:, :2]    # state feedback gains  [kz, kzdot]
        self.ki = K1[:, 2:]    # integrator gain        [ki]
        print("K:", self.K)
        print("ki:", self.ki)

        # ------------------------------------------------------------------ #
        # Disturbance Observer design (D.14)
        # ------------------------------------------------------------------ #
        M_obs   = 5.0
        tr_obs  = tr / M_obs
        zeta_obs = 0.707
        dist_obsv_pole = [-5.0]  # Pole for disturbance observer

        # Augmented plant for disturbance observer
        # state = [z, zdot, d]^T
        self.A2 = np.block([[P.A, P.B],
                            [np.zeros((1, 2)), np.zeros((1, 1))]])
        self.B2 = np.vstack((P.B, 0.0))
        self.C2 = np.hstack((P.Cm, [[0.0]]))

        # Verify observability
        if np.linalg.matrix_rank(cnt.obsv(self.A2, self.C2)) != 3:
            raise ValueError("Augmented System not observable")

        # Desired observer poles
        wn_obs = 2.2 / tr_obs
        obs_char_poly = [1, 2 * zeta_obs * wn_obs, wn_obs ** 2]
        des_obs_poles = np.hstack((np.roots(obs_char_poly), dist_obsv_pole))

        # Compute L via duality trick: place eigenvalues of (A2 - L2 C2)
        self.L2 = cnt.place(self.A2.T, self.C2.T, des_obs_poles).T
        print("L2^T:", self.L2.T)

        # ------------------------------------------------------------------ #
        # Equilibrium / linearisation point
        # ------------------------------------------------------------------ #
        self.x_eq = P.x_eq     # [0, 0] for MSD

        # ------------------------------------------------------------------ #
        # Internal state
        # ------------------------------------------------------------------ #
        # Augmented observer estimate [z_hat, zdot_hat, d_hat]^T
        self.xhat_aug = np.vstack((self.x_eq.copy().astype(float), [[0.0]])) 
        self.u_prev   = np.zeros(1)

        self.error_prev     = 0.0
        self.error_integral = 0.0

    # ---------------------------------------------------------------------- #
    # Main update — called once per time step
    # ---------------------------------------------------------------------- #
    def update_with_measurement(self, r, y):
        """
        Parameters
        ----------
        r : float   reference position z_r
        y : float   measured output z

        Returns
        -------
        u    : float   control input (force)
        xhat : ndarray estimated state [z_hat, zdot_hat]
        dhat : ndarray estimated disturbance [d_hat]
        """
        # 1) Propagate observer one step
        xhat_aug = self.observer_rk4_step(y)
        xhat = xhat_aug[0:2]
        dhat = xhat_aug[2:3]

        # 2) Integrate tracking error using estimated output
        error = r - P.Cr @ xhat
        self.error_integral += P.ts * (error + self.error_prev) / 2.0
        self.error_prev = error

        # 3) State-feedback + integrator + disturbance rejection control law
        x_tilde = xhat - self.x_eq
        u_tilde = (-self.K @ x_tilde
                   - self.ki @ self.error_integral
                   - dhat)  # <-- Disturbance rejection subtraction

        # 4) Saturate
        u_unsat = u_tilde + P.u_eq          # u_eq = 0 for MSD
        u = self.saturate(u_unsat, u_max=P.force_max)

        # 5) Save for next observer step
        self.u_prev = u

        return u.flatten(), xhat.copy(), dhat.flatten()

    # ---------------------------------------------------------------------- #
    # Observer helpers
    # ---------------------------------------------------------------------- #
    def _observer_f(self, xhat_aug, y):
        """Continuous-time augmented observer dynamics."""
        y_error = y - self.C2 @ xhat_aug
        x_tilde_aug = np.vstack((xhat_aug[0:2] - self.x_eq, xhat_aug[2:3]))
        xhat_aug_dot = (self.A2 @ x_tilde_aug
                        + self.B2 @ (self.u_prev - P.u_eq)
                        + self.L2 @ y_error)
        return xhat_aug_dot

    def observer_rk4_step(self, y):
        """Integrate observer equations one step with RK4."""
        k1 = self._observer_f(self.xhat_aug, y)
        k2 = self._observer_f(self.xhat_aug + P.ts / 2 * k1, y)
        k3 = self._observer_f(self.xhat_aug + P.ts / 2 * k2, y)
        k4 = self._observer_f(self.xhat_aug + P.ts * k3, y)

        self.xhat_aug += P.ts * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return self.xhat_aug.copy()