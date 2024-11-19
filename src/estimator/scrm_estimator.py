import jax
import jax.numpy as jnp

from estimator.base_estimator import Estimator
from policy.base_policy import Policy


class SCRM_Estimator(Estimator):
    """Estimator for the classical Multiple importance sampling method

    Args:
        BaseEstimator (object): Base class for all estimators
    """

    def __init__(self,policy, clipping_parameter=1e-6, lambda_=1e-4, variance_penalty=True):
        super().__init__(policy, clipping_parameter=1e-6, lambda_=1e-4, variance_penalty=True)
        # Add any additional initialization code here

    def loss_function(
        self,
        policy,
        features_list,
        targets_list,
        actions_list,
        logged_propensities,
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
        list_len_samples = [len(features_list[i]) for i in range(len(features_list))]

        # self.policy.parameter = theta
        # policy = self.policy
        propens = policy.get_propensity(
            actions_list[-1], features_list[-1], targets_list[-1]
        )
        logged_propens = logged_propensities[-1, : list_len_samples[-1], -1]
        estimate = losses_list[-1]*self.transform_weights(propens, logged_propens,policy.propensity_type )
        return self.objective_function(estimate)
