import numpy as np
import jax
import jax.numpy as jnp

from base_estimator import BaseEstimator
from base_policy import Policy


class MixtureEstimator(BaseEstimator):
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
        freq_len_samples = list_len_samples / jnp.sum(list_len_samples)

        self.policy.parameter = theta
        policy = self.policy

        loss_per_round = []
        for i, j in enumerate(list_len_samples):
            propensities = policy.get_propensity(features_list[i], actions_list[i])

            mixt_propens = logged_propensities_matrix[i, :j, :] @ freq_len_samples
            loss_per_round.append(
                self.transform_weights(propensities, mixt_propens, losses_list[i])
            )
        estimate = jnp.concatenate(loss_per_round)
        return self.objective_function(estimate)
