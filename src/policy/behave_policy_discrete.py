from base_policy import Policy

import numpy as np

import jax
import jax.numpy as jnp


class DiscretePolicy(Policy):
    def __init__(self, random_seed):
        super().__init__()
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)

    def create_pi0(
        self,
        env,
        bonus: float = None,
        n_jobs=4,
    ):

        n_0 = int(len(env.X_train) * 0.05)
        # print('learning pi0 on', n_0, 'data points')
        X_0 = env.X_train[-n_0:, :]
        y_0 = env.y_train[-n_0:, :]
        pi0 = MultiOutputClassifier(OneClassRobustLogisticRegression(), n_jobs=n_jobs)
        pi0.fit(X_0, y_0)

        # making sure every class has non-zero proba and pi0 is not too good
        if bonus is None:
            bonus = exploration_bonus[dataset_name]
        for i in range(env.y_train.shape[1]):
            pi0.estimators_[i].coef_ = pi0.estimators_[i].coef_ + bonus

        return self.pi0
    
    def get_propensity(self, features, actions):
        """Returns the probability of selecting an action given the state

        Args:
            features (array): array of feature vector
            actions (array): array of actions
        """
        # Implement the logic to select an action based on the state

        sampling_probas = np.array([_[:, 1] for _ in pi0.predict_proba(features)]).T
        zero_chosen = np.where(actions == 0)
        propensities = np.array(sampling_probas)
        propensities[zero_chosen] = 1 - sampling_probas[zero_chosen]
        log_propensities = jnp.log(propensities).sum(axis=1)

        propensities = jnp.exp(log_propensities)

        return propensities
    
    def get_actions_and_propensities(self, features, targets):
        """Return actions and associated propensities given features and targets

        Args:
            features (_type_): _description_

            targets (_type_): _description_
        """
        # Implement the logic to update the policy based on the experience

        n = features.shape[0]
        k = targets.shape[1]
        probas = np.array([_[:, 1] for _ in pi0.predict_proba(features)]).T
        actions = (self.rng.uniform(size=(n, k)) < probas).astype(int)
        zero_chosen = np.where(actions == 0)
        propensities = np.array(probas)
        propensities[zero_chosen] = 1 - probas[zero_chosen]
        log_propensities = jnp.log(propensities).sum(axis=1)

        propensities = jnp.exp(log_propensities)

        return actions, propensities

