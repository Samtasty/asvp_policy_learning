import os
import sys
from abc import ABCMeta, abstractmethod


import jaxopt

import jax.numpy as jnp
import numpy as np

from policy.base_policy import Policy

class Estimator(object):
    """base class for all estimators

    Args:
        object (class): base class for all estimators
    """

    def __init__(self, policy, clipping_parameter=1e-6, lambda_=1e-4, variance_penalty=True):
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
        self.clipping_parameter = clipping_parameter
        self.policy = policy
        self.list_of_parameters = []
        self.lambda_=lambda_
        self.variance_penalty=variance_penalty #do you want regular ERM or CRM


    @abstractmethod
    def loss_function(self, theta, features, actions, propensities, losses):
        pass


    def transform_weights(self,propensities,logged_propensities,losses):
        if self.clipping_parameter:
            return losses*(propensities/(logged_propensities+self.clipping_parameter*propensities))
        else:
            return losses*(propensities/logged_propensities)
           
        

    def objective_function(self,estimate):
        if self.variance_penalty:
            return jnp.mean(estimate)+self.lambda_*jnp.sqrt(jnp.var(estimate)/estimate.shape[0])
        else:
            return jnp.mean(estimate)
        
    def optimize(self, init_theta, *args, **kwargs):

        def _loss(theta):
            return self.loss_function(theta, *args)
        
        optimizer = jaxopt.ScipyMinimize(method='L-BFGS-B', fun=_loss, 
                                         maxiter=kwargs.get('maxiter', 1000), 
                                         tol=kwargs.get('tol', 1e-6))
    
        # Run the optimizer and capture the result
        result = optimizer.run(init_theta)
        parameter_opt = result.params

        self.list_of_parameters.append(parameter_opt)

        fun_val = result.state.fun_val

        return parameter_opt, fun_val
      


