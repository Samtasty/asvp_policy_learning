from policy.base_policy import Policy

import numpy as np

import jax
import jax.numpy as jnp

from jax.scipy.special import expit as jexpit
from jax.nn import softmax
import ipdb


class MulticlassPolicy(Policy):
    """A class representing a discrete policy.

    Args:
        parameter (ndarray): Policy parameters.
        random_seed (int): Seed for random number generation.
        epsilon (float, optional): Exploration-exploitation trade-off.
        type (str, optional): Distribution Law of the policy, in a discrete setting the distribution isn't defined analytically .
        contextual_model (object, optional): Model for contextual parameters, also None in a discrete setting.
        propensity_type (str, optional):  Are we using a log trick to treat the propensity ('normal' or 'logarithmic')
    """

    def __init__(
        self,
        parameter,
        random_seed,
        epsilon=None,
        contextual_model=None,
        propensity_type="normal",
        sigma=None,
        type="multiclass",
        log_sigma=None,
    ):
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
        """Model the context to get the parameter

        Args:
            features (array): array of feature vector
        """
        parameter = self.parameter.copy()
        return self.contextual_model._linear_modelling(parameter, features)

    def get_propensity(self, actions, features, targets):
        """Returns the probability of selecting an action given the state

        Args:
            features (array): array of feature vector
            actions (array): array of actions
        """
        # Implement the logic to select an action based on the state

        logits = self.context_modelling(features)
        

        probabilities = softmax(logits, axis=1)
        propensities = probabilities[np.arange(actions.shape[0]), actions]
        return propensities

    def get_actions_and_propensities(self, features, targets):
        """Generate actions and their associated propensities.

        Args:
            features (ndarray): Contextual features.
            targets (ndarray): Target values.

        Returns:
            tuple: Actions and their log-propensities.
        """

        logits = self.context_modelling(features)
        
        probabilities = softmax(logits, axis=1)

        actions = []
        for prob in probabilities:
            cumsum = np.cumsum(prob)
            r = np.random.rand()
            action = np.searchsorted(cumsum, r)
            actions.append(action)
        actions = np.array(actions)
        

        propensities = probabilities[np.arange(actions.shape[0]), actions]
        return actions, propensities

    def online_evaluation(self, env):
        """Perform online evaluation of the policy.

        Args:
            env (Environment): Environment object with test data.

        Returns:
            float: Average propensity across the test data.
        """

        contexts, targets = env.X_test, env.y_test
        logits = self.context_modelling(contexts)
        actions = logits.argmax(axis=1)
        losses = env.sample_losses(actions, contexts, targets)

        return np.mean(losses)
