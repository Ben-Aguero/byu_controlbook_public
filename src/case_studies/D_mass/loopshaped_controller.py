# 3rd-Party
import numpy as np

# local (controlbook)
from . import params as P
from .loopshaping import controller, prefilter
from ..common import ControllerBase, loopshaping_tools as ls


class MassControllerLoopshaped(ControllerBase):
    def __init__(self):
        assert prefilter is not None  # make type checkers happy

        # convert TFs to digital filters
        self.prefilter = ls.DigitalFilter(prefilter, P.ts)
        self.controller = ls.DigitalFilter(controller, P.ts)

    def update_with_state(self, r, x):
        y = x[:1]
        u, _ = self.update_with_measurement(r, y)
        return u

    def update_with_measurement(self, r, y):
        z_r = r[0]
        z = y[0]

        # This controller does not use velocity information, so we don't need
        # to estimate it; just return None for that part of the state estimate.
        # Instead, this controller uses a history of previous z values
        # internally in its digital filters.
        xhat = np.array([z, None], dtype=np.float64)

        # prefilter the reference
        z_r_filtered = self.prefilter.update(z_r)

        # filtered error signal
        error = z_r_filtered - z

        # update controller
        F_tilde = self.controller.update(error)

        # no feedback linearization for mass
        F = F_tilde
        u_unsat = np.array([F])
        u = np.clip(u_unsat, -P.force_max, P.force_max)

        return u, xhat