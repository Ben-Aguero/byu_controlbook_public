import numpy as np
import case_studies.H_hummingbird.params as P


class HummingbirdControllerPID:
    """
    Combined PID controller for the BYU Hummingbird (Lab H.10).

    Combines the longitudinal and lateral controllers and adds integral
    action to both in order to achieve zero steady-state error even in
    the presence of model uncertainty or constant disturbances.

    Longitudinal loop (pitch θ)
    ───────────────────────────
    PID with feedback-linearising feedforward:
        F_eq  = (m1·ℓ1 + m2·ℓ2)·(g/ℓT)·cos(θ)   [gravity cancel]
        F̃     = kp_θ·ẽ + ki_θ·∫ẽ dt − kd_θ·θ̇
        F     = F̃ + F_eq

    Lateral loops (yaw ψ, roll ϕ) — successive loop closure
    ─────────────────────────────────────────────────────────
    Outer yaw loop  (PID) → commanded roll angle ϕ_c:
        ϕ_c = kp_ψ·ẽ_ψ + ki_ψ·∫ẽ_ψ dt − kd_ψ·ψ̇_hat

    Inner roll loop (PD)  → torque τ:
        τ   = kp_ϕ·(ϕ_c − ϕ) − kd_ϕ·ϕ̇_hat

    Anti-windup
    ───────────
    Both integrators are clamped to a symmetric limit after every update.

    Motor mixing
    ────────────
    [f_l, f_r] = mixer @ [F, τ]
    u_l = clip(f_l / km, 0, 1)
    u_r = clip(f_r / km, 0, 1)

    Gain design (pole-placement)
    ────────────────────────────
    Inner roll:
        kp_ϕ = ωn_ϕ² · J1x
        kd_ϕ = 2·ζ_ϕ·ωn_ϕ · J1x

    Outer yaw:
        b_ψ  = Fe·ℓT / (J1z + J2z + J3z + ℓ1²m1 + ℓ2²m2 + ℓ3x²m3 + ℓ3y²m3)
        kp_ψ = ωn_ψ² / b_ψ
        kd_ψ = 2·ζ_ψ·ωn_ψ / b_ψ

    Longitudinal:
        b_θ  = ℓT / (m1·ℓ1² + m2·ℓ2² + J1y + J2y)
        kp_θ = ωn_θ² / b_θ
        kd_θ = 2·ζ_θ·ωn_θ / b_θ

    Integral gains (ki_θ, ki_ψ) are tunable — start small and increase
    until steady-state error is eliminated without excessive overshoot.
    """

    def __init__(
        self,
        # ── Longitudinal (pitch) tuning ──────────────────────────────────────
        tr_theta: float = 1.0,
        zeta_theta: float = 0.707,
        ki_theta: float = 0.5,
        int_limit_theta: float = 2.0,
        # ── Lateral (yaw / roll) tuning ──────────────────────────────────────
        tr_psi: float = 3.0,
        zeta_phi: float = 0.707,
        zeta_psi: float = 0.707,
        M: float = 10.0,
        ki_psi: float = 0.05,
        int_limit_psi_deg: float = 10.0,
    ):
        """
        Args
        ----
        tr_theta        : pitch rise time (s).
        zeta_theta      : pitch damping ratio.
        ki_theta        : pitch integral gain.
        int_limit_theta : anti-windup clamp for pitch integrator (N·s).
        tr_psi          : yaw rise time (s). Roll tr = tr_psi / M.
        zeta_phi        : damping ratio for roll (inner) loop.
        zeta_psi        : damping ratio for yaw (outer) loop.
        M               : bandwidth separation factor (10–20).
        ki_psi          : yaw integral gain.
        int_limit_psi_deg: anti-windup clamp for yaw integrator (degrees of
                          commanded roll equivalent).
        """
        # ── Physical parameters ──────────────────────────────────────────────
        self.m1    = P.m1
        self.m2    = P.m2
        self.m3    = P.m3
        self.ell1  = P.ell1
        self.ell2  = P.ell2
        self.ell3x = P.ell3x
        self.ell3y = P.ell3y
        self.ellT  = P.ellT
        self.d     = P.d
        self.g     = P.g
        self.J1x   = P.J1x
        self.J1y   = P.J1y
        self.J1z   = P.J1z
        self.J2y   = P.J2y
        self.J2z   = P.J2z
        self.J3z   = P.J3z
        self.beta  = P.beta

        # ── Motor constant (maps force → normalised PWM) ─────────────────────
        # km is estimated at the hover equilibrium.  Tune on hardware via GUI.
        self.km = (self.m1 * self.ell1 + self.m2 * self.ell2) * (self.g / self.ellT)

        # ── Equilibrium force used for yaw gain calculation (θe = 0) ─────────
        self.Fe = (self.m1 * self.ell1 + self.m2 * self.ell2) * self.g / self.ellT

        # ── Derivative state (finite-difference + low-pass) ──────────────────
        self.phi_prev      = P.phi0
        self.psi_prev      = P.psi0
        self.phidiff_hat   = P.phidot0
        self.psidiff_hat   = P.psidot0

        # ════════════════════════════════════════════════════════════════════
        #  LONGITUDINAL GAINS  (pitch θ)
        # ════════════════════════════════════════════════════════════════════
        # Plant gain:  θ̈ = b_θ · F̃
        self.b_theta = self.ellT / (
            self.m1 * self.ell1 ** 2
            + self.m2 * self.ell2 ** 2
            + self.J1y
            + self.J2y
        )

        self.tr_theta   = tr_theta
        self.zeta_theta = zeta_theta
        self.wn_theta   = 2.2 / tr_theta

        # PD gains (pole placement)
        self.kp_theta = self.wn_theta ** 2 / self.b_theta
        self.kd_theta = 2.0 * self.zeta_theta * self.wn_theta / self.b_theta

        # Integral gain + anti-windup
        self.ki_theta        = ki_theta
        self.theta_error_int = 0.0
        self.int_limit_theta = int_limit_theta

        # ════════════════════════════════════════════════════════════════════
        #  LATERAL GAINS  (inner roll ϕ, outer yaw ψ)
        # ════════════════════════════════════════════════════════════════════
        self.M        = M
        self.zeta_phi = zeta_phi
        self.zeta_psi = zeta_psi

        self.tr_psi = tr_psi
        self.tr_phi = tr_psi / M           # inner loop is M× faster

        self.wn_phi = 2.2 / self.tr_phi
        self.wn_psi = 2.2 / self.tr_psi

        # Inner roll loop (PD)
        self.kp_phi = self.wn_phi ** 2 * self.J1x
        self.kd_phi = 2.0 * self.zeta_phi * self.wn_phi * self.J1x

        # Outer yaw loop plant gain
        J_yaw_denom = (
            self.J1z
            + self.J2z
            + self.J3z
            + self.ell1  ** 2 * self.m1
            + self.ell2  ** 2 * self.m2
            + self.ell3x ** 2 * self.m3
            + self.ell3y ** 2 * self.m3
        )
        self.b_psi = self.Fe * self.ellT / J_yaw_denom

        # Outer yaw loop (PID)
        self.kp_psi = self.wn_psi ** 2 / self.b_psi
        self.kd_psi = 2.0 * self.zeta_psi * self.wn_psi / self.b_psi
        self.ki_psi = ki_psi

        self.psi_error_int   = 0.0
        self.int_limit_psi   = np.radians(int_limit_psi_deg)   # [rad] of ϕ_c

        # Maximum commanded roll angle (keeps linearisation valid)
        self._phi_max_cmd = np.radians(20.0)

        self._print_gains()

    # ── Pretty-print ────────────────────────────────────────────────────────
    def _print_gains(self):
        print("══ Hummingbird PID Controller (H.10) ══════════════════════════")
        print(f"  [Longitudinal / Pitch θ]")
        print(f"    tr={self.tr_theta:.2f}s  ωn={self.wn_theta:.3f}  "
              f"kp={self.kp_theta:.4f}  kd={self.kd_theta:.4f}  "
              f"ki={self.ki_theta:.4f}")
        print(f"    b_θ={self.b_theta:.4f}  anti-windup ±{self.int_limit_theta:.2f}")
        print(f"  [Lateral / Roll ϕ (inner PD)]")
        print(f"    M={self.M}  tr={self.tr_phi:.3f}s  ωn={self.wn_phi:.3f}  "
              f"kp_ϕ={self.kp_phi:.6f}  kd_ϕ={self.kd_phi:.6f}")
        print(f"  [Lateral / Yaw ψ (outer PID)]")
        print(f"    tr={self.tr_psi:.2f}s  ωn={self.wn_psi:.3f}  "
              f"kp_ψ={self.kp_psi:.6f}  kd_ψ={self.kd_psi:.6f}  "
              f"ki_ψ={self.ki_psi:.6f}")
        print(f"    b_ψ={self.b_psi:.4f}  Fe={self.Fe:.4f} N  "
              f"anti-windup ±{np.degrees(self.int_limit_psi):.1f}°")
        print("═══════════════════════════════════════════════════════════════")

    # ── Internal helper: filtered roll/yaw rate estimates ───────────────────
    def _update_lateral_derivatives(self, phi: float, psi: float):
        """
        Compute low-pass filtered finite-difference derivatives for ϕ and ψ.
        Updates self.phidiff_hat and self.psidiff_hat in-place.
        """
        raw_phi_dot = (phi - self.phi_prev) / P.ts
        self.phidiff_hat = (
            self.beta * self.phidiff_hat + (1.0 - self.beta) * raw_phi_dot
        )
        self.phi_prev = phi

        raw_psi_dot = (psi - self.psi_prev) / P.ts
        self.psidiff_hat = (
            self.beta * self.psidiff_hat + (1.0 - self.beta) * raw_psi_dot
        )
        self.psi_prev = psi

    # ── Main update ─────────────────────────────────────────────────────────
    def update(
        self,
        theta_r: float,
        psi_r: float,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the PWM commands for both motors.

        Args
        ----
        theta_r : pitch reference (rad).
        psi_r   : yaw reference (rad).
        x       : full state [ϕ, θ, ψ, ϕ̇, θ̇, ψ̇]  (shape: (6,)).

        Returns
        -------
        np.ndarray([u_l, u_r]) : normalised motor commands in [0, 1].
        """
        phi   = x[0]
        theta = x[1]
        psi   = x[2]
        # θ̇ is available directly from the state vector
        thetadot = x[4]

        # ── Filtered ϕ̇ and ψ̇ estimates ──────────────────────────────────────
        self._update_lateral_derivatives(phi, psi)

        # ════════════════════════════════════════════════════════════════════
        #  LONGITUDINAL CONTROL  →  F
        # ════════════════════════════════════════════════════════════════════

        theta_error = theta_r - theta

        # Integrate with anti-windup clamping
        self.theta_error_int += theta_error * P.ts
        self.theta_error_int = np.clip(
            self.theta_error_int, -self.int_limit_theta, self.int_limit_theta
        )

        # Feedback-linearising feedforward (cancels gravity at current θ)
        F_eq = (
            (self.m1 * self.ell1 + self.m2 * self.ell2)
            * (self.g / self.ellT)
            * np.cos(theta)
        )

        # PID perturbation force
        F_tilde = (
            self.kp_theta * theta_error
            - self.kd_theta * thetadot
            + self.ki_theta * self.theta_error_int
        )

        F = F_tilde + F_eq

        # ════════════════════════════════════════════════════════════════════
        #  LATERAL CONTROL  →  τ  (successive-loop closure)
        # ════════════════════════════════════════════════════════════════════

        # --- Outer yaw loop: PID → commanded roll angle ϕ_c ----------------
        psi_error = psi_r - psi

        self.psi_error_int += psi_error * P.ts
        self.psi_error_int = np.clip(
            self.psi_error_int, -self.int_limit_psi, self.int_limit_psi
        )

        phi_c = (
            self.kp_psi * psi_error
            - self.kd_psi * self.psidiff_hat
            + self.ki_psi * self.psi_error_int
        )

        # Saturate: large roll angles break the linearisation
        phi_c = np.clip(phi_c, -self._phi_max_cmd, self._phi_max_cmd)

        # --- Inner roll loop: PD → torque τ ----------------------------------
        tau = self.kp_phi * (phi_c - phi) - self.kd_phi * self.phidiff_hat

        # ════════════════════════════════════════════════════════════════════
        #  MOTOR MIXING  →  [u_l, u_r]
        # ════════════════════════════════════════════════════════════════════
        #   [f_l, f_r] = mixer @ [F, τ]
        #   u          = clip(f / km, 0, 1)
        forces = P.mixer @ np.array([F, tau])
        f_l, f_r = forces[0], forces[1]

        u_l = np.clip(f_l / self.km, 0.0, 1.0)
        u_r = np.clip(f_r / self.km, 0.0, 1.0)

        return np.array([u_l, u_r])

    # ── Convenience: longitudinal-only (pitch constrained tests) ─────────────
    def update_longitudinal_only(
        self, theta_r: float, x: np.ndarray
    ) -> np.ndarray:
        """
        Pitch-only update — lateral torque is forced to zero.
        Useful when roll and yaw are physically constrained during tuning.

        Returns np.ndarray([u_l, u_r]).
        """
        self._update_lateral_derivatives(x[0], x[2])   # keep state consistent

        theta     = x[1]
        thetadot  = x[4]
        theta_err = theta_r - theta

        self.theta_error_int += theta_err * P.ts
        self.theta_error_int = np.clip(
            self.theta_error_int, -self.int_limit_theta, self.int_limit_theta
        )

        F_eq = (
            (self.m1 * self.ell1 + self.m2 * self.ell2)
            * (self.g / self.ellT)
            * np.cos(theta)
        )
        F = (
            self.kp_theta * theta_err
            - self.kd_theta * thetadot
            + self.ki_theta * self.theta_error_int
            + F_eq
        )

        forces = P.mixer @ np.array([F, 0.0])
        u_l = np.clip(forces[0] / self.km, 0.0, 1.0)
        u_r = np.clip(forces[1] / self.km, 0.0, 1.0)
        return np.array([u_l, u_r])

    # ── Convenience: lateral-only (pitch constrained, roll/yaw free) ─────────
    def update_lateral_only(
        self, psi_r: float, x: np.ndarray
    ) -> np.ndarray:
        """
        Lateral-only update — keeps pitch at the current equilibrium trim.
        Useful when pitch is physically constrained during tuning.

        Returns np.ndarray([u_l, u_r]).
        """
        phi = x[0]
        psi = x[2]
        self._update_lateral_derivatives(phi, psi)

        psi_error = psi_r - psi
        self.psi_error_int += psi_error * P.ts
        self.psi_error_int = np.clip(
            self.psi_error_int, -self.int_limit_psi, self.int_limit_psi
        )

        phi_c = (
            self.kp_psi * psi_error
            - self.kd_psi * self.psidiff_hat
            + self.ki_psi * self.psi_error_int
        )
        phi_c = np.clip(phi_c, -self._phi_max_cmd, self._phi_max_cmd)
        tau = self.kp_phi * (phi_c - phi) - self.kd_phi * self.phidiff_hat

        # Hold pitch at current trim (θe = 0)
        theta   = x[1]
        F_eq    = (
            (self.m1 * self.ell1 + self.m2 * self.ell2)
            * (self.g / self.ellT)
            * np.cos(theta)
        )

        forces = P.mixer @ np.array([F_eq, tau])
        u_l = np.clip(forces[0] / self.km, 0.0, 1.0)
        u_r = np.clip(forces[1] / self.km, 0.0, 1.0)
        return np.array([u_l, u_r])