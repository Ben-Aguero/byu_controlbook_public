import numpy as np
import case_studies.H_hummingbird.params as P


class HummingbirdControllerFullPD:
    """
    Lateral PD controller for the BYU Hummingbird (Lab H.8).

    Uses successive loop closure:
      - Outer loop: yaw (ψ) error → commanded roll angle (ϕ_c)
      - Inner loop: roll (ϕ) error → torque command (τ)

    Design equations (pole-placement via characteristic-polynomial matching):
      Inner roll loop:
        ψ̈_ϕ(s) / ψ̈_ϕᵈ(s) = (kpϕ/J1x) / (s² + (kdϕ/J1x)s + (kpϕ/J1x))
        → kpϕ = ωnϕ² · J1x
        → kdϕ = 2·ζϕ·ωnϕ · J1x

      Outer yaw loop (DC-gain of inner loop ≈ 1):
        bψ = Fe·ℓT / (J1z + J2z + J3z + ℓ1²m1 + ℓ2²m2 + ℓ3x²m3 + ℓ3y²m3)
        → kpψ = ωnψ² / bψ
        → kdψ = 2·ζψ·ωnψ / bψ

    Bandwidth separation: ωnϕ = M · ωnψ  (M in [10, 20])
    """

    def __init__(self, tr_psi=3.0, zeta_phi=0.707, zeta_psi=0.707, M=10):
        """
        Args:
            tr_psi  : desired yaw rise time (s). Roll rise time = tr_psi / M.
            zeta_phi: damping ratio for roll loop.
            zeta_psi: damping ratio for yaw loop.
            M       : bandwidth separation factor (10–20).
        """
        # ── Physical parameters ──────────────────────────────────────────────
        self.J1x   = P.J1x
        self.J1z   = P.J1z
        self.J2z   = P.J2z
        self.J3z   = P.J3z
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
        self.beta  = P.beta

        # ── Equilibrium force (θe = 0) ───────────────────────────────────────
        # Fe = (m1·ℓ1 + m2·ℓ2)·g / ℓT
        self.Fe = (self.m1 * self.ell1 + self.m2 * self.ell2) * self.g / self.ellT

        self.phi_prev = P.phi0
        self.psi_prev = P.psi0
        self.phidiff_hat = P.phidot0
        self.psidiff_hat = P.psidot0

        # ── b_ψ: yaw plant gain ──────────────────────────────────────────────
        # From Eq. 4.8:  ψ̈ = bψ · ϕ̃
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

        # ── Design parameters ────────────────────────────────────────────────
        self.zeta_phi = zeta_phi
        self.zeta_psi = zeta_psi
        self.M        = M

        # Rise times
        self.tr_psi = tr_psi
        self.tr_phi = tr_psi / M          # inner loop is M× faster

        # Natural frequencies  (tr ≈ 2.2 / ωn for ζ = 0.707)
        self.wn_phi = 2.2 / self.tr_phi
        self.wn_psi = 2.2 / self.tr_psi

        # ── Roll (inner loop) gains ──────────────────────────────────────────
        # Matching s² + (kdϕ/J1x)s + (kpϕ/J1x) = s² + 2ζϕ·ωnϕ·s + ωnϕ²
        self.kp_phi = self.wn_phi ** 2 * self.J1x
        self.kd_phi = 2.0 * self.zeta_phi * self.wn_phi * self.J1x

        # ── Yaw (outer loop) gains ───────────────────────────────────────────
        # Matching s² + kdψ·bψ·s + kpψ·bψ = s² + 2ζψ·ωnψ·s + ωnψ²
        self.kp_psi = self.wn_psi ** 2 / self.b_psi
        self.kd_psi = 2.0 * self.zeta_psi * self.wn_psi / self.b_psi
        
        # NEW: Add integral gain and state variables for Lab H.10
        self.ki_psi = 0.05  # Tune this in simulation/hardware
        self.psi_error_int = 0.0
        
        # Anti-windup limit for the integrator (e.g., limit the max roll 
        # angle contribution from the integrator to 10 degrees)
        self.psi_int_limit = np.radians(10.0)

        print("── Lateral PD Controller (H.8) ─────────────────────────────")
        print(f"  Bandwidth separation M     : {M}")
        print(f"  Roll  tr={self.tr_phi:.2f}s  ωn={self.wn_phi:.3f}  "
              f"kp_ϕ={self.kp_phi:.6f}  kd_ϕ={self.kd_phi:.6f}")
        print(f"  Yaw   tr={self.tr_psi:.2f}s  ωn={self.wn_psi:.3f}  "
              f"kp_ψ={self.kp_psi:.6f}  kd_ψ={self.kd_psi:.6f}")
        print(f"  b_ψ = {self.b_psi:.4f}   Fe = {self.Fe:.4f} N")
        print("─────────────────────────────────────────────────────────────")

    # ── Public attributes for easy access ───────────────────────────────────
    @property
    def phi_max_cmd(self):
        """Maximum commanded roll angle (rad). Keeps the linearisation valid."""
        return np.radians(20.0)

    def update_roll_only(self, phi_r: float, x: np.ndarray) -> float:
        """
        Inner roll loop only — directly command a roll angle.
        Yaw is not controlled; it responds naturally to whatever roll is applied.

        Args:
            phi_r : reference roll angle (rad)
            x     : full state [ϕ, θ, ψ, ϕ̇, θ̇, ψ̇]

        Returns:
            tau (float): torque command (N·m)
        """
        phi    = x[0]
        phi_diff = (phi - self.phi_prev) / P.ts
        self.phidiff_hat = self.beta * self.phidiff_hat + (1 - self.beta) * phi_diff
        self.phi_prev = phi
        # phidot = x[3]

        tau = self.kp_phi * (phi_r - phi) - self.kd_phi * self.phidiff_hat
        return tau

    def update(self, psi_r: float, x: np.ndarray) -> float:
        """
        Compute the torque command τ for the lateral dynamics.
        """
        phi    = x[0]
        phidot = (phi - self.phi_prev) / P.ts
        self.phidiff_hat = self.beta * self.phidiff_hat + (1 - self.beta) * phidot
        self.phi_prev = phi
        
        psi    = x[2]
        psidot = (psi - self.psi_prev) / P.ts
        self.psidiff_hat = self.beta * self.psidiff_hat + (1 - self.beta) * psidot
        self.psi_prev = psi

        # NEW: 1. Calculate yaw error
        psi_error = psi_r - psi
        
        # NEW: 2. Integrate yaw error and apply anti-windup clamping
        self.psi_error_int += psi_error * P.ts
        self.psi_error_int = np.clip(self.psi_error_int, -self.psi_int_limit, self.psi_int_limit)

        # ── Outer yaw loop: error → commanded roll ───────────────────────────
        # NEW: 3. Add the integral term to the outer loop command
        phi_c = self.kp_psi * psi_error - self.kd_psi * self.psidiff_hat + self.ki_psi * self.psi_error_int

        # Saturate: linearisation breaks down for large roll angles
        phi_c = np.clip(phi_c, -self.phi_max_cmd, self.phi_max_cmd)

        # ── Inner roll loop: roll error → torque (REMAINS PD) ────────────────
        tau = self.kp_phi * (phi_c - phi) - self.kd_phi * self.phidiff_hat

        return tau