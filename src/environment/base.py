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

    def __init__(self, random_seed=42):
        """Initializes the class

        Attributes:
            size (int): size of the dataset
            random_seed (int): random seed for randomized experiments
            rng (numpy.RandomState): random generator for randomization
            train_size (float): train/test ratio
            val_size (float): train/val ratio
            evaluation_offline (bool): perform evaluation offline only, for synthetic dataset this is False

        Note:
            Setup done in auxiliary private method
        """
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)

    @abstractmethod
    def sample_contexts(self, n_samples):
        pass

    @abstractmethod
    def sample_logging_actions(self, n_samples):
        pass

    @abstractmethod
    def sample_losses(self, actions, contexts):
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
    
        