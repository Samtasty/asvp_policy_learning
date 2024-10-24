import os
import sys
from abc import ABCMeta, abstractmethod

import numpy as np

base_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../..")
sys.path.append(base_dir)

from sklearn.model_selection import GridSearchCV
from sklearn.base import clone



class Environment(object):
    """General abstract class for policy learning environments.

    Attributes
    ----------
    rng : RandomState
        Random number generator for reproducibility.
    _settings : dict
        Configuration settings for the estimator.
    _verbose : bool
        Whether to print verbose output.
    _fitted : bool
        Whether the estimator has been fitted.
    _regularize : bool
        Whether regularization is enabled.
    _bandwidth : float
        Bandwidth parameter for kernel density estimation.

    """
    __metaclass__ = ABCMeta

    def __init__(self, settings, verbose, *args, **kwargs):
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
        self._verbose = bool(verbose)
        self._fitted = False
        self._regularize = settings['regularization']
        self._bandwidth = settings['bandwidth']

    @property
    def verbose(self):
        """Returns whether verbose mode is enabled."""
        return self._verbose


    @abstractmethod
    def sample_contexts(self, n_samples):
        pass

    @abstractmethod
    def sample_logging_actions(self, n_samples):
        pass

    @abstractmethod
    def sample_rewards(self, actions, contexts, ):
        """Estimates causal effect on data.

        Parameters
        ----------
        t : array-like, shape (n_samples,)
            Treatment values, binary.
        m : array-like, shape (n_samples,)
            Mediator values, binary and unidimensional.
        x : array-like, shape (n_samples, n_features_covariates)
            Covariates (potential confounders).
        y : array-like, shape (n_samples,)
            Outcome values, continuous.

        """
        pass
    
        