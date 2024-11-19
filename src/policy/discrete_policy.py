from policy.base_policy import Policy

import numpy as np

import jax
import jax.numpy as jnp

from jax.scipy.special import expit as jexpit



class DiscretePolicy(Policy):
    def __init__(self, parameter, random_seed,epsilon=0,type=None,contextual_model=None,propensity_type='logarithmic'):
        super().__init__()
        self.parameter = parameter
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)
        self.epsilon = epsilon
        self.type = type
        self.contextual_model = contextual_model
        self.propensity_type = propensity_type

    def create_start_parameter(self, env):
        d = env.dimension
        beta = jnp.array(np.zeros(d))
        self.parameter = beta

    def context_modelling(self, features):
        pass


    def get_propensity(self, actions,features,targets):
        """Returns the probability of selecting an action given the state

        Args:
            features (array): array of feature vector
            actions (array): array of actions
        """
        # Implement the logic to select an action based on the state

        wx = jnp.dot(features, self.parameter)
        unif_wx= jnp.dot(features, jnp.zeros_like(self.parameter))
        actions_sign = 2 * actions - 1
        sigm = (1-self.epsilon)*jexpit(actions_sign * wx)+self.epsilon*jexpit(actions_sign * unif_wx)
        log_sum = jnp.log(sigm).sum(axis=1)


        return log_sum

    def get_actions_and_propensities(self, features, targets):
        n, k = features.shape[0], targets.shape[1]
        wx = jnp.dot(features, self.parameter)

        unif_wx= jnp.dot(features, jnp.zeros_like(self.parameter))
        actions_sign = jnp.array(2 * targets - 1)
        sigm = (1-self.epsilon)*jexpit(actions_sign * wx)+self.epsilon*jexpit(actions_sign * unif_wx)

        # get actions
        actions = (self.rng.uniform(size=(n, k)) < sigm).astype(int)
        zero_chosen = np.where(actions == 0)

        propensities = np.array(sigm)
        propensities[zero_chosen] = 1 - sigm[zero_chosen]

        log_propensities = jnp.log(propensities).sum(axis=1)

        
        return actions, log_propensities

        """Return actions and associated propensities given features and targets

        Args:
            features (_type_): _description_

            targets (_type_): _description_
        """
        # Implement the logic to update the policy based on the experience

    def online_evaluation(self, env):
        contexts, targets = env.X_test, env.y_test
        y_invert = 1 - targets

        wx = jnp.dot(contexts, self.parameter)
        unif_wx= jnp.dot(contexts, jnp.zeros_like(self.parameter))
        actions_sign = 2 * y_invert - 1
        sigm = (1-self.epsilon)*jexpit(actions_sign * wx)+self.epsilon*jexpit(actions_sign * unif_wx)

        
        return sigm.sum() / (targets.shape[1] * targets.shape[0])
