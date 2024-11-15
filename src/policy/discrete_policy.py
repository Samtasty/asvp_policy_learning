from base_policy import Policy

import numpy as np

import jax
import jax.numpy as jnp


class DiscretePolicyBehave(Policy):
    def __init__(self, parameter, random_seed):
        super().__init__()
        self.parameter = parameter
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)

    def get_propensity(self, features, actions):
        """Returns the probability of selecting an action given the state

        Args:
            features (array): array of feature vector
            actions (array): array of actions
        """
        # Implement the logic to select an action based on the state

        wx = jnp.dot(features, self.parameter)
        actions_sign = 2 * actions - 1
        sigm = jexpit(actions_sign * wx)
        log_sum = jnp.log(sigm).sum(axis=1)
        return jnp.exp(log_sum)

    def get_actions_and_propensities(self, features, targets):

        wx = jnp.dot(features, self.parameter)
        actions_sign = 2 * targets - 1
        sigm = jexpit(actions_sign * wx)
        #get actions
        actions = (self.rng.uniform(size=(n, k)) < sigm).astype(int)
        zero_chosen = np.where(actions == 0)

        propensities = np.array(sigm)
        propensities[zero_chosen] = 1 - sigm[zero_chosen]

        log_propensities = jnp.log(propensities).sum(axis=1)

        propensities = jnp.exp(log_propensities)
        return actions, propensities

        """Return actions and associated propensities given features and targets

        Args:
            features (_type_): _description_

            targets (_type_): _description_
        """
        # Implement the logic to update the policy based on the experience


    def expected_hamming_loss(self, contexts, targets):
        y_invert = 1 - targets
        invert_probas = self.predict_proba(contexts, y_invert)
        return invert_probas.sum() / (targets.shape[1] * targets.shape[0])    

