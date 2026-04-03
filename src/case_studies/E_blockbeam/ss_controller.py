import numpy as np
import control as ctrl

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design

class BlockbeamSSController(ControllerBase):
    def __init__(self):
        super().__init__()
        self.Ts = P.ts # Integration time step from params
        
        # 1. Controller design parameters
        tr_theta = 0.18 # tuned value from chapter 8
        zeta_theta = 0.707
        tr_z = 1.2 # tuned value
        zeta_z = 0.707
        
        # Integrator pole: pick something slightly slower than the z-dynamics
        integrator_pole = -0.5
        
        # 2. Augmented State-Space Model
        # x_aug = [z, theta, z_dot, theta_dot, z_int]^T
        A_aug = np.block([
            [P.A, np.zeros((4, 1))],
            [-P.Cr, 0]
        ])
        B_aug = np.block([
            [P.B],
            [0]
        ])
        
        # 3. Compute Augmented Gains
        des_theta_poles = utils_design.get_2nd_order_poles(tr_theta, zeta_theta)
        des_z_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        
        # Combine all 5 desired poles
        des_poles = np.hstack([des_theta_poles, des_z_poles])
        des_poles_aug = np.append(des_poles, integrator_pole)
        
        # Place poles and extract gains K (1x4) and ki (scalar)
        K_aug = ctrl.place(A_aug, B_aug, des_poles_aug)
        self.K = K_aug[0, 0:4]
        self.ki = -K_aug[0, 4] 
        
        # 4. Initialize Controller States
        self.integrator = 0.0
        self.error_d1 = 0.0
        
        # Linearization / Equilibrium points [cite: 21-23]
        self.x_eq = P.x_eq
        self.u_eq = P.u_eq

    def update_with_state(self, r, x):
        # Extract z-reference (r can be a scalar or an array depending on the generator)
        r_z = r[0] if isinstance(r, (np.ndarray, list)) else r
        
        # Calculate tracking error (Cr @ x selects x[0], which is z)
        error = r_z - x[0]
        
        # Update integrator using trapezoidal rule
        self.integrator = self.integrator + (self.Ts / 2.0) * (error + self.error_d1)
        self.error_d1 = error
        
        # Control law: u_tilde = -K(x - x_eq) + ki * int_error
        x_tilde = x - self.x_eq
        u_tilde = -self.K @ x_tilde + self.ki * self.integrator
        
        # Total force with equilibrium offset
        u_unsat = u_tilde + self.u_eq[0]
        
        # Saturate based on physical limits
        u = self.saturate(u_unsat, u_max=P.force_max, u_min=-P.force_max)
        
        # Anti-windup: Back-calculate the integrator if the actuator saturates
        if u != u_unsat:
            self.integrator = self.integrator - (self.Ts / self.ki) * (u_unsat - u)
            
        # Return as a 2D-compatible array to prevent the common visualizer error
        return np.array([u])

    def update_with_measurement(self, r, y):
        raise NotImplementedError("This controller only uses state feedback.")