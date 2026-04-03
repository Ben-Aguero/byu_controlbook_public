import numpy as np
import case_studies.H_hummingbird.params as P

class HummingbirdControllerLonPD:
    def __init__(self):
        # Params
        self.m1 = P.m1
        self.ell1 = P.ell1
        self.m2 = P.m2
        self.ell2 = P.ell2
        self.J1y = P.J1y
        self.J2y = P.J2y
        self.ellT = P.ellT
        self.d = P.d
        self.g = P.g
        
        # Identified motor constant (Estimated from GUI defaults. Tune this on hardware!)
        self.km = (self.m1 * self.ell1 + self.m2 * self.ell2) * (self.g / self.ellT) 
        
        self.ki = 0.5
        self.error_int = 0.0
        self.int_limit = 2.0  # Anti-windup clamp limit (tune as needed)
        
        # Calculate b_theta dynamically based on params to prevent hardcoding errors
        self.b_theta = self.ellT / (
            self.m1 * self.ell1**2 + 
            self.m2 * self.ell2**2 + 
            self.J1y + self.J2y
        )
        
        # Design requirements for rise time and damping ratio
        self.tr = 1.0
        self.zeta = 0.707
        self.wn = 2.2 / self.tr
        
        # Calculate PD Gains using pole placement matching
        self.kp = (self.wn**2) / self.b_theta
        self.kd = (2.0 * self.zeta * self.wn) / self.b_theta

    def update(self, theta_r, x):
        theta = x[1]
        thetadot = x[4]
        
        # 1. Calculate Error
        error = theta_r - theta
        
        # 2. Integrate Error (with basic clamping anti-windup)
        self.error_int += error * P.ts
        self.error_int = np.clip(self.error_int, -self.int_limit, self.int_limit)
        
        # 3. Feedback linearized force
        F_eq = (self.m1 * self.ell1 + self.m2 * self.ell2) * (self.g / self.ellT) * np.cos(theta)
        
        # 4. PID control force
        F_tilde = self.kp * error - self.kd * thetadot + self.ki * self.error_int
        
        # 5. Total longitudinal force
        F = F_tilde + F_eq
        tau = 0.0
        
        # Convert to PWM and Saturate
        f_l = 0.5 * (F + tau / self.d)
        f_r = 0.5 * (F - tau / self.d)
        u_l = np.clip(f_l / self.km, 0.0, 1.0)
        u_r = np.clip(f_r / self.km, 0.0, 1.0)
        
        return np.array([u_l, u_r])