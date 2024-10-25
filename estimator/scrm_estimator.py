import numpy as np
import jax
import jax.numpy as jnp

from base_estimator import BaseEstimator
from base_policy import Policy


class SCRM_Estimator(BaseEstimator):
    """Estimator for the classical Multiple importance sampling method

    Args:
        BaseEstimator (object): Base class for all estimators
    """

    def __init__(self):
        super().__init__()
        # Add any additional initialization code here

    def loss_function(
        self,
        theta,
        features_list,
        actions_list,
        logged_propensities_matrix,
        losses_list,
    ):
        """return the loss function for the mixture estimator

        Args:
            theta (Array):parameter of the policy to optimize
            features_list (list): list of the past context sampled from the previous round
            actions_list (list): list of the past actions sampled from the previous round
            logged_propensities_matrix (Array): matrix of the logged propensities for all the previous rounds
            losses_list (list): list of the past losses sampled from the previous round

        Returns:
            float: the mixture estimator objective
        """
        list_len_samples = jnp.array(
            [len(features_list[i]) for i in range(len(features_list))]
        )
        policy = Policy(theta)
        propens = policy.get_propensity(features_list[-1], actions_list[-1])
        logged_propens = logged_propensities_matrix[-1, : list_len_samples[-1], -1]
        estimate = self.transform_weights(propens, logged_propens, losses_list[-1])
        return self.objective_function(estimate)


