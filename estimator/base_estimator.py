import os
import sys
from abc import ABCMeta, abstractmethod


import jaxopt

import numpy as np
from base_policy import Policy

class Estimator(object):
    """base class for all estimators

    Args:
        object (class): base class for all estimators
    """

    def __init__(self,alpha,settings, theta_zero, theta_star,lambda_,transform,objective):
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
        self.list_of_policies=[]
        self.lambda_=lambda_
        self.transform=transform #do you simply divide in the IPS or do you use the clipping method
        self.objective=objective #do you want regular ERM or CRM



    @abstractmethod
    def loss_function(self, theta,features,actions,propensities, losses):


        pass

        

    def transform_weights(self,propensities,logged_propensities,losses):
        if self.transform=='clip':
            return losses*(propensities/(logged_propensities+self.alpha*propensities))
        elif self.transform=='classic':
            return losses*(propensities/logged_propensities)
           
        

    def objective_function(self,estimate):
        if self.objective=='ERM':
            return np.mean(estimate)
        elif self.objective=='CRM':
            return np.mean(estimate)+self.lambda_*jnp.sqrt(*np.var(estimate)/len(estimate))
        
    def optimize(self,**args):

        def _loss(theta):
            return self.loss_function(theta,**args)
        
        optimizer = jaxopt.ScipyMinimize(method='L-BFGS-B', fun=_loss, 
                                         maxiter=loss_args.get('maxiter', 1000), 
                                         tol=loss_args.get('tol', 1e-6))
    
        optimizer.run(theta)
        theta_opt=optimizer.x
        self.list_of_policies.append(Policy(theta_opt))
      


