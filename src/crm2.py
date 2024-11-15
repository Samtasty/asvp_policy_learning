import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

import os
import sys
import csv

# Get the current working directory
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

from policy.base_policy import Policy
from policy.continuous_policy import Continuous_Policy
from policy.continuous_policy import Continuous_Policy

from utils.utils import display_experiment, dataset_split, online_evaluation
from policy.models.contextual_modelling import ContextualModel
from utils.loader import get_env_by_name
from estimator.crm_estimator import CRM_Estimator
from utils.logger import LossHistory

env_name = "pricing"
random_seed = 42
settings = {
    "contextual_modelling": "linear",
    "data": "geometrical",
    "n_0": 1000,
    "M": 10,
    "validation": False,
}

# %%
lambda_grid = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])

list_of_samples = np.repeat(settings["n_0"], settings["M"])
rng = np.random.RandomState(random_seed)
env = get_env_by_name(env_name, random_seed)
display_experiment(random_seed, env, "CRM")

# %%
# Model setting
contextual_model = ContextualModel(settings["contextual_modelling"])
pi_0_params = rng.normal(size=env.dimension + 1)

# create the policy that instantiate the estimator
policy_0 = Continuous_Policy(
    parameter=pi_0_params,
    contextual_model=contextual_model,
    random_seed=random_seed,
    type="normal",
)


# create the logging policy associated to the environment


behavior_policy = env.LoggingPolicy(env)
## Add the logging policy to the list of policies used in the environment

env.add_policy(behavior_policy)


estimator = CRM_Estimator(policy_0)
scrm_m_loss_history = LossHistory("CRM-M")

optimal_theta, pistar_determinist = env.get_optimal_parameter(
    settings["contextual_modelling"]
)
optimal_loss = online_evaluation(optimal_theta, contextual_model, env, random_seed)

# %%
# Logging data

for i, j in enumerate(list_of_samples):
    # sample data from the environment with the last policy
    env.update_round(j)
    cumulated_losses = np.sum(env.list_of_losses[-1])
    optimized_theta, loss_crm = estimator.optimize(
        env, model=contextual_model, type="normal", seed=i
    )

    optimized_theta_val = optimized_theta._value

    # create a new policy with the optimized theta
    estimator.policy.parameter = optimized_theta_val
    new_policy = Continuous_Policy(
        parameter=optimized_theta_val,
        contextual_model=contextual_model,
        random_seed=i,
        type="normal",
    )

    # add the new policy to the list of policies used in the environment
    env.add_policy(behavior_policy)

    online_loss = online_evaluation(optimized_theta, contextual_model, env, i)
    loss_crm = loss_crm._value
    regret = online_loss - optimal_loss
    scrm_m_loss_history.update(
        optimized_theta, online_loss, regret, loss_crm, cumulated_losses, 0.0, 0.0, j
    )
    scrm_m_loss_history.show_last()
