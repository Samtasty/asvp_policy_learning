import os
import sys
from abc import ABCMeta, abstractmethod


import jaxopt

import numpy as np
from policy.base_policy import Policy

class Estimator(object):
    """base class for all estimators

    Args:
        object (class): base class for all estimators
    """

    def __init__(self, clipping_parameter, lambda_, policy, variance_penalty=True):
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
        self.list_of_policies=[]
        self.lambda_=lambda_
        self.variance_penalty=variance_penalty #do you want regular ERM or CRM


    @abstractmethod
    def loss_function(self, theta,features,actions,propensities, losses):
        pass


    def transform_weights(self,propensities,logged_propensities,losses):
        if self.transform=='clip':
            return losses*(propensities/(logged_propensities+self.alpha*propensities))
        elif self.transform=='classic':
            return losses*(propensities/logged_propensities)
           
        

    def objective_function(self,estimate):
        if self.variance_penalty:
            return np.mean(estimate)+self.lambda_*jnp.sqrt(*np.var(estimate)/len(estimate))
        else:
            return np.mean(estimate)
        
    def optimize(self,**args):

        def _loss(theta):
            return self.loss_function(theta,**args)
        
        optimizer = jaxopt.ScipyMinimize(method='L-BFGS-B', fun=_loss, 
                                         maxiter=args.get('maxiter', 1000), 
                                         tol=args.get('tol', 1e-6))
    
        optimizer.run(self.policy.parameter)
        parameter_opt=optimizer.x
        self.list_of_policies.append(Policy(parameter_opt))
      


