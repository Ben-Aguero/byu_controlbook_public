# 3rd-party
import numpy as np
import control as ctrl

# local (controlbook)
from . import params as P
from ..common import ControllerBase
from ..control import utils_design

class VTOLControllerSS(ControllerBase):
    def __init__(self, use_single_system: bool = False):
        super().__init__()
        if use_single_system:
             raise NotImplementedError("Integrator design is provided for the decoupled subsystems.")
            
        self.Ts = P.ts # Integration time step from params [cite: 25]
        
        # --- 1. Longitudinal (Altitude) Controller Design ---
        tr_h = 2.0
        zeta_h = 0.95
        # Choose an integrator pole slower than the dominant h poles
        integrator_pole_lon = -1.0 
        
        des_h_poles = utils_design.get_2nd_order_poles(tr_h, zeta_h)
        des_h_poles_aug = np.append(des_h_poles, integrator_pole_lon)
        
        # Augmented matrices: x_lon_aug = [h, hdot, h_int]^T
        A_lon_aug = np.block([
            [P.A_lon, np.zeros((2, 1))],
            [-P.Cr_lon, 0]
        ])
        B_lon_aug = np.block([
            [P.B_lon],
            [0]
        ])
        
        # Compute gains K_lon and ki_lon
        K_lon_aug = ctrl.place(A_lon_aug, B_lon_aug, des_h_poles_aug)
        self.K_lon = K_lon_aug[0, 0:2]
        self.ki_lon = -K_lon_aug[0, 2]
        
        # --- 2. Lateral (Horizontal) Controller Design ---
        tr_theta = 0.4
        zeta_theta = 0.9
        M = 10.0 # Time scale separation
        tr_z = tr_theta * M
        zeta_z = 0.9
        # Choose an integrator pole slower than the dominant z poles
        integrator_pole_lat = -0.3 
        
        des_theta_poles = utils_design.get_2nd_order_poles(tr_theta, zeta_theta)
        des_z_poles = utils_design.get_2nd_order_poles(tr_z, zeta_z)
        des_poles_lat = np.hstack([des_theta_poles, des_z_poles])
        des_poles_lat_aug = np.append(des_poles_lat, integrator_pole_lat)
        
        # Augmented matrices: x_lat_aug = [z, theta, zdot, thetadot, z_int]^T
        A_lat_aug = np.block([
            [P.A_lat, np.zeros((4, 1))],
            [-P.Cr_lat, 0]
        ])
        B_lat_aug = np.block([
            [P.B_lat],
            [0]
        ])
        
        # Compute gains K_lat and ki_lat
        K_lat_aug = ctrl.place(A_lat_aug, B_lat_aug, des_poles_lat_aug)
        self.K_lat = K_lat_aug[0, 0:4]
        self.ki_lat = -K_lat_aug[0, 4]
        
        # --- 3. Initialize Controller States ---
        self.integrator_lon = 0.0
        self.error_lon_d1 = 0.0
        self.integrator_lat = 0.0
        self.error_lat_d1 = 0.0
        
        # Equilibrium points [cite: 34-40]
        self.x_lon_eq = P.x_lon_eq
        self.x_lat_eq = P.x_lat_eq
        self.u_eq = P.u_eq

    def update_with_state(self, r, x):
        # Extract references
        r_z = r[0]
        r_h = r[1]
        
        # 1. Calculate Errors
        x_lon = x[[1, 4]]
        error_lon = r_h - x_lon[0] # h_ref - h
        
        x_lat = x[[0, 2, 3, 5]]
        error_lat = r_z - x_lat[0] # z_ref - z
        
        # 2. Tentatively update integrators using trapezoidal rule
        integrator_lon_next = self.integrator_lon + (self.Ts / 2.0) * (error_lon + self.error_lon_d1)
        integrator_lat_next = self.integrator_lat + (self.Ts / 2.0) * (error_lat + self.error_lat_d1)
        
        # 3. Compute Control Law (u_tilde = -K(x - x_eq) + ki * int_error)
        x_lon_tilde = x_lon - self.x_lon_eq
        F_tilde = -self.K_lon @ x_lon_tilde + self.ki_lon * integrator_lon_next
        
        x_lat_tilde = x_lat - self.x_lat_eq
        tau_tilde = -self.K_lat @ x_lat_tilde + self.ki_lat * integrator_lat_next
        
        # Combine into generalized forces and apply mixer [cite: 31-33]
        u_FT_tilde = np.array([np.squeeze(F_tilde), np.squeeze(tau_tilde)])
        u_tilde = P.mixer @ u_FT_tilde
        u_unsat = u_tilde + self.u_eq
        
        # 4. Saturate physical motors
        u = np.zeros(2)
        u[0] = self.saturate(u_unsat[0], u_max=P.fr_max, u_min=0.0)
        u[1] = self.saturate(u_unsat[1], u_max=P.fr_max, u_min=0.0)
        
        # 5. Anti-Windup Logic
        # If neither motor is saturated, commit the integrator updates
        if np.allclose(u, u_unsat):
            self.integrator_lon = integrator_lon_next
            self.integrator_lat = integrator_lat_next
            
        # Keep track of previous errors
        self.error_lon_d1 = error_lon
        self.error_lat_d1 = error_lat
        
        return u

    def update_with_measurement(self, r, y):
        raise NotImplementedError("This controller requires full state feedback.")