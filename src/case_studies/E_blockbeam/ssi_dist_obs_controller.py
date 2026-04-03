# 3rd-party
import numpy as np
import control as cnt

# local (controlbook)
from . import params as P
from ..common import ControllerBase


class BlockbeamSSIDOController(ControllerBase):
    """
    E.13 — Observer-based state feedback with integrator for the
    block-on-beam system.

    State:   x = [z, theta, zdot, thetadot]^T   (4 states)
    Input:   u = F  (force on beam)
    Measured output: y = [z, theta]^T  (Cm = eye(2,4))
    Reference output: z only           (Cr = eye(1,4), row 0)

    Uses a Luenberger observer to estimate the full state from [z, theta]
    measurements, then feeds the estimate into the state feedback +
    integrator controller designed in E.12.
    """

    def __init__(self):
        # ------------------------------------------------------------------ #
        # Controller design  (same structure as E.12)
        # ------------------------------------------------------------------ #
        tr    = 0.5       # rise time (s) — tune as needed
        zeta  = 0.707
        integrator_pole = [-3.0]  # tune as needed

        # Augmented plant: state = [z, theta, zdot, thetadot, e_integral]
        A1 = np.block([[P.A, np.zeros((4, 1))],
                       [-P.Cr, np.zeros((1, 1))]])
        B1 = np.vstack((P.B, np.zeros((1, 1))))

        # Verify controllability of augmented system
        if np.linalg.matrix_rank(cnt.ctrb(A1, B1)) != 5:
            raise ValueError("Augmented system not controllable")

        # Desired closed-loop poles (4 controller + 1 integrator)
        wn = 2.2 / tr
        des_char_poly   = [1, 2 * zeta * wn, wn ** 2]
        des_sys_poles   = np.roots(des_char_poly)
        # Place two additional controller poles faster than integrator
        extra_pole      = [-2 * zeta * wn]
        extra_pole2     = [-2 * zeta * wn * 1.1]
        des_poles = np.hstack((des_sys_poles, extra_pole, extra_pole2,
                               integrator_pole))

        K1 = cnt.place(A1, B1, des_poles)
        self.K  = K1[:, :4]   # state feedback gains
        self.ki = K1[:, 4:]   # integrator gain

        print("K:", self.K)
        print("ki:", self.ki)

        # ------------------------------------------------------------------ #
        # Observer design  (M × faster than controller)
        # ------------------------------------------------------------------ #
        M_obs    = 5.0
        tr_obs   = tr / M_obs
        zeta_obs = 0.707

        # Verify observability of original (un-augmented) plant
        if np.linalg.matrix_rank(cnt.ctrb(P.A.T, P.Cm.T)) != 4:
            raise ValueError("System not observable")

        # Desired observer poles (4, matching state dimension)
        wn_obs = 2.2 / tr_obs
        obs_char_poly = [1, 2 * zeta_obs * wn_obs, wn_obs ** 2]
        obs_sys_poles = np.roots(obs_char_poly)
        # Two additional observer poles
        extra_obs1 = [-2 * zeta_obs * wn_obs]
        extra_obs2 = [-2 * zeta_obs * wn_obs * 1.1]
        obs_poles = np.hstack((obs_sys_poles, extra_obs1, extra_obs2))

        # L via duality: place eigenvalues of (A - L Cm)
        self.L = cnt.place(P.A.T, P.Cm.T, obs_poles).T
        print("L^T:", self.L.T)

        # ------------------------------------------------------------------ #
        # Equilibrium
        # ------------------------------------------------------------------ #
        self.x_eq = P.x_eq   # [z_eq, 0, 0, 0]
        self.u_eq = P.u_eq   # equilibrium force

        # ------------------------------------------------------------------ #
        # Internal state
        # ------------------------------------------------------------------ #
        self.xhat           = self.x_eq.copy().astype(float)
        self.u_prev         = self.u_eq.copy().astype(float)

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
        y : ndarray measured output [z_m, theta_m]

        Returns
        -------
        u    : ndarray  control input force, shape (1,)
        xhat : ndarray  estimated state [z, theta, zdot, thetadot]
        """
        # 1) Propagate observer one step
        xhat = self.observer_rk4_step(y)

        # 2) Integrate z tracking error using estimated output
        z_hat = P.Cr @ xhat
        error = r - z_hat
        self.error_integral += P.ts * (error + self.error_prev) / 2.0
        self.error_prev = error

        # 3) State-feedback + integrator control law  (tilde vars)
        x_tilde = xhat - self.x_eq
        u_tilde = -self.K @ x_tilde - self.ki * self.error_integral

        # 4) Add equilibrium force and saturate
        u_unsat = u_tilde + self.u_eq
        u = self.saturate(u_unsat, u_max=P.force_max)

        # 5) Save for next observer step
        self.u_prev = u

        return u.flatten(), xhat.copy()

    # ---------------------------------------------------------------------- #
    # Observer helpers
    # ---------------------------------------------------------------------- #
    def _observer_f(self, xhat, y):
        """Continuous-time Luenberger observer dynamics (in tilde coords)."""
        y_error = y - P.Cm @ xhat
        x_tilde = xhat - self.x_eq
        u_tilde = float(self.u_prev.flat[0]) - float(self.u_eq.flat[0])
        xhat_dot = P.A @ x_tilde + P.B.flatten() * u_tilde + self.L @ y_error
        return xhat_dot

    def observer_rk4_step(self, y):
        """Integrate observer one RK4 step, return updated xhat."""
        k1 = self._observer_f(self.xhat, y)
        k2 = self._observer_f(self.xhat + P.ts / 2 * k1, y)
        k3 = self._observer_f(self.xhat + P.ts / 2 * k2, y)
        k4 = self._observer_f(self.xhat + P.ts * k3, y)

        self.xhat += P.ts * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return self.xhat.copy()