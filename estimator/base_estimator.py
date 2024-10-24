import os
import sys
from abc import ABCMeta, abstractmethod

import numpy as np

class Estimator(object):
    """base class for all estimators

    Args:
        object (class): base class for all estimators
    """

    def __init__(self,alpha,settings, theta_zero, theta_star):
        """Initializes the Estimator.

        Parameters
        ----------
        settings : dict
            Estimator configuration settings.
        verbose : bool
            Whether to enable verbose output.
        args, kwargs : optional
            Additional arguments.

        """
        self.rng = np.random.RandomState(123)
        self._settings = settings
        self.alpha=alpha
        self.theta_zero= theta_zero
        self.theta_star=theta_star
        self.list_of_thetas=[]


    @abstractmethod
    def fit(self, loss_function,X,actions,propensities, losses):

        pass

        