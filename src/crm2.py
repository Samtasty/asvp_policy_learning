import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

import os
import sys
import csv
import argparse


# Get the current working directory
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

from policy.base_policy import Policy
from policy.continuous_policy import Continuous_Policy
from policy.discrete_policy import DiscretePolicy
from utils.utils import display_experiment, dataset_split, online_evaluation
from policy.models.contextual_modelling import ContextualModel
from utils.loader import (
    get_env_by_name,
    uniform_split,
    gaussian_split,
    doubling_split,
    split_method,
)
from estimator.crm_estimator import CRM_Estimator
from utils.logger import LossHistory

def experiment(args):

    env_name = "tmc2007/tmc2007"
    policy_type = "discrete"
    policy_dic = {"continuous": Continuous_Policy, "discrete": DiscretePolicy}
    random_seed = 4
    settings = {
        "policy_type": args.policy_type,
        "contextual_modelling": "linear",
        "data": "geometrical",
        "n_0": args.n_0,
        "M": 5,
        "validation": False,
        "pdf_type": None,
        "epsilon": 0,
        "clipping_parameter": 1e-3,
        "lambda_": 1e-4,
        "variance_penalty": False,
        "split": "doubling",
    }

    total_samples = settings["n_0"] * (2 ** (settings["M"] - 1))
    list_of_samples = split_method(
        settings["split"], total_samples, settings["M"], settings["n_0"]
    )

    print(list_of_samples)
    # %%
    lambda_grid = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    rng = np.random.RandomState(random_seed)
    env = get_env_by_name(env_name, random_seed)
    display_experiment(random_seed, env, "CRM")

    # %%
    # Model setting
    contextual_model = ContextualModel(settings["contextual_modelling"])
    pi_0_params = rng.normal(size=env.param_dimension)

    # create the policy that instantiate the estimator
    policy_0 = policy_dic[policy_type](
        parameter=pi_0_params,
        contextual_model=contextual_model,
        random_seed=random_seed,
        type=settings["pdf_type"],
        epsilon=settings["epsilon"],
    )

    # create the logging policy associated to the environment
    behavior_policy = env.LoggingPolicy(env, random_seed)

    ## Add the logging policy to the list of policies used in the environment
    env.add_policy(behavior_policy)

    # define the estimator
    estimator = CRM_Estimator(policy_0)
    scrm_m_loss_history = LossHistory("CRM")

    # compute the optimal theta
    if policy_type == "continuous":
        optimal_theta, pistar_determinist = env.get_optimal_parameter(
            settings["contextual_modelling"]
        )
        optimal_loss = online_evaluation(optimal_theta, contextual_model, env, random_seed)
    else:
        pi0, pistar = env.make_baselines_skylines(env.X_train, env.y_train)
        optimal_loss = env.online_evaluation_star(pistar)

    # %%
    # Logging data

    for i, j in enumerate(list_of_samples):
        print(j)
        # sample data from the environment with the last policy
        env.update_round(j)
        cumulated_losses = np.sum(env.list_of_losses[-1])
        optimized_theta, loss_crm = estimator.optimize(
            env, model=contextual_model, type=settings["pdf_type"], seed=i
        )

        optimized_theta_val = optimized_theta._value

        # create a new policy with the optimized theta
        estimator.policy.parameter = optimized_theta_val
        new_policy = policy_dic[policy_type](
            parameter=optimized_theta_val,
            contextual_model=contextual_model,
            random_seed=i,
            type=settings["pdf_type"],
            epsilon=settings["epsilon"]
        )

        # add the new policy to the list of policies used in the environment
        env.add_policy(behavior_policy)

        online_loss = new_policy.online_evaluation( env)
        loss_crm = loss_crm._value
        regret = online_loss - optimal_loss
        scrm_m_loss_history.update(
            optimized_theta, online_loss, regret, loss_crm, cumulated_losses, 0.0, 0.0, j
        )
        scrm_m_loss_history.show_last()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run scripts for the evaluation of methods')
    parser.add_argument('--n_0', nargs="?", type=int, default=100, help='initial number of samples')
    parser.add_argument('--policy_type', nargs="?", default='discrete',  choices=['discrete', 'lognormal', 'normal'],
                        help='policy type')
    parser.add_argument('--estimator', nargs="?", default='mis',  choices=['mis', 'mixt', 'ips'],
                        help='policy type')
    experiment(parser.parse_args())
    