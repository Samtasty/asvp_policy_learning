# %%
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
from utils.utils import display_experiment, dataset_split, online_evaluation
from policy.models.contextual_modelling import ContextualModel
from utils.loader import get_env_by_name
from estimator.scrm_estimator import SCRM_Estimator
from utils.logger import LossHistory

env_name = 'pricing'
random_seed = 42
settings = {
    'contextual_modelling': 'linear',
    'data': 'geometrical',
    'n_0': 1000,
    'M': 100,
    'validation': False,
}
# %%
lambda_grid = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])

env = get_env_by_name(env_name, random_seed)
display_experiment(random_seed, env, 'CRM')
# %%
# Model setting
contextual_modelling = ContextualModel(settings['contextual_modelling'])
policy = Policy('log_normal', contextual_modelling, 42)
policy.create_start_parameter(env)
estimator = SCRM_Estimator(policy)
scrm_m_loss_history = LossHistory("SCRM-M")

# %%
if settings['data'] == 'geometrical':
    n_samples = settings['n_0']
else:
    n_samples = settings['T']//settings['M']

optimal_theta, pistar_determinist = env.get_optimal_parameter(settings['contextual_modelling'])
optimal_loss = online_evaluation(optimal_theta, contextual_modelling, env, random_seed)

# %%
# Logging data
theta = policy.parameter
logging_data = env.get_logging_data(n_samples)
rng = np.random.RandomState(random_seed)
actions, contexts, losses, propensities = logging_data
losses_valid = np.zeros_like(lambda_grid)

for m in range(settings['M']):

    # Optimization
    print('Round {}'.format(m))

    init_parameter = jnp.array(theta, dtype='float32')

    if settings['validation']:

        train_logging_data, valid_logging_data = dataset_split(contexts, actions, losses, propensities, random_seed)

        for idx, lbd in enumerate(lambda_grid):
            estimator.lbd = lbd
            optimized_theta, loss_crm = optimize(estimator.objective_function, init_parameter, train_logging_data)
            crm_loss_valid = estimator.evaluate(optimized_theta._value, valid_logging_data)
            losses_valid[idx] = crm_loss_valid

        lbd = lambda_grid[np.argmin(losses_valid)]
        estimator.lbd = lbd
        optimized_theta, loss_crm = optimize(estimator.objective_function, init_parameter, logging_data)

    else:
        optimized_theta, loss_crm = estimator.optimize(init_parameter, contexts, actions, propensities, losses)

    ### New logging data
    theta = optimized_theta._value
    loss_crm = loss_crm._value

    if settings['data'] == 'geometrical':
        n_samples *= 2

    contexts, potentials = env.sample_data(n_samples, m)
    contextual_param = contextual_modelling.get_parameter(theta, contexts)
    actions = rng.normal(contextual_param, env.logging_scale, n_samples)
    losses = env.get_losses_from_actions(potentials, actions)
    propensities = norm(loc=contextual_param, scale=env.logging_scale).pdf(actions)
    logging_data = actions, contexts, losses, propensities

    ## Record
    online_loss = online_evaluation(theta, contextual_modelling, env, random_seed)
    # regret = online_loss - optimal_loss
    regret = 0.
    cumulated_losses = np.sum(losses)

    scrm_m_loss_history.update(optimized_theta, online_loss, regret, loss_crm, cumulated_losses, 0., 0., n_samples)
    scrm_m_loss_history.show_last()

# %%
