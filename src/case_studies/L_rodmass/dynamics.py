# 3rd-party
import numpy as np
import sympy as sp

# local (controlbook)
from . import params as P
from ..common import DynamicsBase
# from .equations_of_motion import EOM


class RodMassDynamics(DynamicsBase):
    """
    Rod-Mass system dynamics - point mass on massless rod with nonlinear spring.
    
    The system consists of a point mass m attached to a massless rod of length ell,
    connected to a wall with a nonlinear rotary spring and damper. 
    """

    def __init__(self, alpha=0.0):
        """
        Initialize the rod-mass system dynamics.
        
        Args:
            alpha: Parameter uncertainty scaling factor as a percentage. 
        """
        super().__init__(
            state0=np.array([P.theta0, P.thetadot0]),
            u_min=-P.tau_max,
            u_max=P.tau_max,
            dt=P.ts,
        )
        
        # Randomize physical parameters for uncertainty analysis
        self.m = self.randomize_parameter(P.m, alpha)
        self.ell = self.randomize_parameter(P.ell, alpha)
        self.k1 = self.randomize_parameter(P.k1, alpha)
        self.k2 = self.randomize_parameter(P.k2, alpha)
        self.b = self.randomize_parameter(P.b, alpha)
        self.g = P.g  # Gravity is well-known, don't randomize


    def f(self, x, u):
        """
        State evolution equation: xdot = f(x,u)
        
        Args:
            x: State vector 
            u: Input vector 
            
        Returns:
            xdot: State derivative 
        """

        # TODO: implement your dynamics here ... 
        # If you are doing it by hand
        #   1. Derive your EOM using Euler-Lagrange (or Newton's laws).
        #   2. Identify your configuration variable (e.g., x for a sliding mass).
        #   3. Group all terms containing the highest derivative (e.g., x_ddot) on the left side of the equals sign.
        #   4. Move all other terms (forces, springs, gravity, damping) to the right side.
        #   5. Divide by whatever coefficient is attached to your highest derivative (usually the mass $m$ or moment of inertia J).

        # OR you could do (not working great)
        # x (or theta) = sp.Function('x')(t)  # define x as a function of time
        # x_dot = sp.diff(x, t)  # velocity
        # x_ddot = sp.diff(x_dot, t)  # acceleration
        # x_ddot_sol = sp.solve(EOM, x_ddot)[0]  # solve EOM for x_ddot
        # Where EOM is the equation of motion from the .py file
        # Force the states and inputs to be scalar floats to strip away ANY secret 
        # NumPy dimensions that might have bubbled up from the controllers!
        theta = float(x[0])
        thetadot = float(x[1])
        
        # np.ravel() completely flattens the array so [0] is guaranteed to be a raw number
        tau = float(np.ravel(u)[0]) 
        
        inertia = self.m * (self.ell ** 2)
        friction = self.b * thetadot

        # Note the negative sign on the gravity term!
        theta_ddot = (tau - self.b * thetadot - self.m * self.g * self.ell * np.cos(theta) - self.k1 * theta - self.k2 * theta**3) / (self.m * self.ell**2)
        
        xdot = np.array([thetadot, theta_ddot])
        return xdot



    def h(self):
        """
        Output equation: y = h(x)
        
        Returns:
            y: Output vector
        """
        # TODO: implement your output equation here ...
        theta = self.state[0]
        y = np.array([theta])
        return y
