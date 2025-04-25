import os
import sys
from abc import ABCMeta, abstractmethod


import jaxopt

import jax.numpy as jnp
import numpy as np

from policy.base_policy import Policy
from policy.continuous_policy import ContinuousPolicy
from policy.discrete_policy import DiscretePolicy
from policy.multiclass_policy import MulticlassPolicy
import ipdb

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
    def loss_function(self, policy, features,targets, actions, propensities, losses):
        pass


    def transform_weights(self,propensities,logged_propensities,propensity_type):

        

        
        if propensity_type == "normal":
            if self.clipping_parameter:
                return propensities/(logged_propensities+self.clipping_parameter*propensities)
            else:
                return propensities/logged_propensities
        elif propensity_type == "logarithmic":
            if self.clipping_parameter:
                a=propensities-(logged_propensities+ self.clipping_parameter*propensities)
                b=jnp.clip(a, -50, 50)
                
                return jnp.exp(b)
            else:
                a=propensities-logged_propensities
                b=jnp.clip(a, -50, 50)
                return jnp.exp(b)


        

    def objective_function(self,estimate):
        if self.variance_penalty:
            
            return jnp.mean(estimate)+self.lambda_*jnp.sqrt(jnp.sum(jnp.cov(estimate)))
        else:
            return jnp.sum(estimate)
        
    def optimize(self,env, model, type, max_iter=500, tol=None, seed=42):

        def _loss(theta):
            if type == "normal" or type == "log_normal":
                policy = ContinuousPolicy(theta, type=type,sigma=env.logging_scale,log_sigma=env.start_sigma, contextual_model=model ,random_seed=seed)
            if type == "discrete":

                policy = DiscretePolicy(theta, contextual_model=model ,random_seed=seed,epsilon=0)
            elif type == "multiclass":
                policy=  MulticlassPolicy(theta, contextual_model=model ,random_seed=seed,epsilon=0)
            return self.loss_function(
                policy,
                env.list_of_features,
                env.list_of_targets,
                env.list_of_actions,
                env.matrix_of_propensities,
                env.list_of_losses,
            )


            
        
        optimizer = jaxopt.ScipyMinimize(method='L-BFGS-B', fun=_loss, 
                                         maxiter=max_iter, 
                                         tol=tol)
    
        # Run the optimizer and capture the result
        initial_param= self.policy.parameter.copy()
        result = optimizer.run(initial_param)
        parameter_opt = result.params

        self.list_of_parameters.append(parameter_opt)

        fun_val = result.state.fun_val
        
        return parameter_opt, fun_val
      


