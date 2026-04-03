import numpy as np
import control as ctrl
from .import params as P
from ..common import ControllerBase
from ..control import utils_design
from ..control.state_space_control import StateSpaceController

class MassSSController(ControllerBase):
    def __init__(self, ts: float = P.ts):
        super().__init__()
        self.ts = ts  # Simulation time step [cite: 152]
        
        # Controller design parameters [cite: 109, 110]
        tr = 1.65 
        zeta = 0.707
        integrator_pole = -0.5 # Chosen to be slower than dominant poles
        
        # 1. Augmented State-Space Model
        # Augmented state: [z, z_dot, z_integrator]^T
        # A_aug = [[A, 0], [-Cr, 0]]
        A_aug = np.block([
            [P.A, np.zeros((2, 1))],
            [-P.Cr, 0]
        ])
        # B_aug = [[B], [0]]
        B_aug = np.block([
            [P.B],
            [0]
        ])
        
        # 2. Compute Augmented Gains [cite: 33, 112]
        # Get dominant poles from 2nd order requirements [cite: 87, 94]
        des_poles = utils_design.get_2nd_order_poles(tr, zeta)
        # Add the integrator pole
        des_poles_aug = np.append(des_poles, integrator_pole)
        
        # Compute gain K_aug = [K, -ki]
        K_aug = ctrl.place(A_aug, B_aug, des_poles_aug)
        self.K = K_aug[0, 0:2]
        self.ki = -K_aug[0, 2] # Note the sign convention for the integrator gain
        
        # 3. Initialize Controller States
        self.integrator = 0.0
        self.error_d1 = 0.0 # For trapezoidal integration
        
        # Linearization/Equilibrium points [cite: 117-122, 155-157]
        self.x_eq = P.x_eq
        self.u_eq = P.u_eq

    def update_with_state(self, r, x):
        # Calculate tracking error relative to equilibrium [cite: 123-125]
        z_ref = r
        z_meas = x[0]
        error = z_ref - z_meas
        
        # Update integrator using trapezoidal rule
        self.integrator = self.integrator + (self.ts / 2.0) * (error + self.error_d1)
        self.error_d1 = error
        
        # Control law: u_tilde = -K*x_tilde + ki*integrator [cite: 45, 128]
        x_tilde = x - self.x_eq
        u_tilde = -self.K @ x_tilde + self.ki * self.integrator
        
        # Total force with saturation [cite: 130, 131, 172]
        u_unsat = u_tilde[0] + self.u_eq[0]
        u = self.saturate(u_unsat, u_max=P.force_max)
        
        # Anti-windup: adjust integrator if saturated
        if u != u_unsat:
            self.integrator = self.integrator - (self.ts / self.ki) * (u_unsat - u)
            
        return np.array([u])

    def update_with_measurement(self, r, y):
        raise NotImplementedError("This controller requires full state feedback.")