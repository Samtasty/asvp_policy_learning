import os
import sys
from abc import ABCMeta, abstractmethod

import numpy as np

import jax
import jax.numpy as jnp


class Policy(object):
    def __init__(self,parameter, type, contextual_model, random_seed):

        self.type = type
        self.contextual_model = contextual_model
        self.sigma = 1
        self.parameter=parameter
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)

    def create_start_parameter(self, env):
        d = env.dimension
        if self.contextual_model.name == 'linear':
            self.parameter = np.concatenate([np.array([1.]), self.rng.normal(scale=env.parameter_scale, size=d)])

        elif self.contextual_model.name == 'polynomial':
            self.parameter = self.rng.normal(scale=env.parameter_scale, size=d ** 2 + d + 1)
        else:
            raise NotImplementedError

    def context_modelling(self, features):
        return self.contextual_model.get_parameter(self.parameter, features)

    def get_propensity(self, features, actions):
        """Returns propensity of the policy for given actions and features

        Args:
            features (list): list of features
            actions (list): list of actions

        Returns:
            array: propensities
        """
        if self.type == "log_normal":
            return log_normal(actions, self.context_modelling(features), self.sigma)
        elif self.type == "normal":
            return normal(actions, self.context_modelling(features), self.sigma)
        

    def get_actions_and_propensities(self, features):
        """Return actions and propensities for given features

        Args:
            features (list): list of features

        Returns:
            array: actions and propensities
        """
        contexted_features = self.context_modelling(features)
        if self.type == "log_normal":

            actions = self.rng.lognormal(
                mean=contexted_features, sigma=self.sigma, size=features.shape[0]
            )
            propensities = self.get_propensity(actions, features)
            return actions, propensities

        elif self.type == "normal":
            actions = self.rng.normal(
                loc=contexted_features, scale=self.sigma, size=features.shape[0]
            )
            propensities = self.get_propensity(features,actions)
            return actions, propensities


def log_normal(action, mu, sigma):
    """Log-normal distribution PDF policy

    Args:
        action (np.array)
        mu (np.array): parameter of log normal pdf
        sigma (np.array): parameter of log normal pdf
    """
    return jnp.exp(-((jnp.log(action) - mu) ** 2) / (2 * sigma**2)) / (
        action * sigma * jnp.sqrt(2 * np.pi)
    )


def normal(action, mu, sigma):
    """Normal distribution PDF policy

    Args:
        action (np.array)
        mu (np.array): parameter of normal pdf
        sigma (np.array): parameter of normal pdf
    """
    return jnp.exp(-((action - mu) ** 2) / (2 * sigma**2)) / (sigma * jnp.sqrt(2 * np.pi))
