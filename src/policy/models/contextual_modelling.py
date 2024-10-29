import os
import sys
from abc import ABCMeta, abstractmethod

import numpy as np

import jax
import jax.numpy as jnp


class ContextualModel(object):

    def __init__(self, name):
        self.name = name

    def _linear_modelling(self, parameter, features):
        intercept_coeff, mean_coeff = parameter[0], parameter[1:]
        
        if isinstance(features, list):
            context_theta = []
            for j in range(len(features)):
                context_theta.append(jnp.dot(features[j], mean_coeff) + intercept_coeff)
            return context_theta

        else:
            intercept_coeff, mean_coeff = parameter[0], parameter[1:]
            mean = jnp.dot(features, mean_coeff) + intercept_coeff
            return mean

    def _polynomial_modelling(self, parameter, features):
        n = features.shape[1]
        intercept, coeff_lin, coeff_kern = (
            parameter[0],
            parameter[1 : n + 1],
            parameter[n + 1 :],
        )
        if isinstance(features, list):
            context_theta = []
            for j in range(len(features)):
                f = jnp.einsum("ij,ih->ijh", features[j], features[j]).reshape(
                    features[j].shape[0], -1
                )
                m_kern = jnp.dot(f, coeff_kern)
                m_linear = jnp.dot(features[j], coeff_lin) + intercept
                mean = m_kern + m_linear
                context_theta.append(mean)
            return context_theta
        
        else:
            m_linear = jnp.dot(features, coeff_lin) + intercept
            f = jnp.einsum("ij,ih->ijh", features, features).reshape(
                features.shape[0], -1
            )
            m_kern = jnp.dot(f, coeff_kern)
            mean = m_kern + m_linear
            return mean

    def get_parameter(self, parameter, features):
        if self.name == "linear":
            return self._linear_modelling(parameter, features)
        elif self.name == "polynomial":
            return self._polynomial_modelling(parameter, features)
        