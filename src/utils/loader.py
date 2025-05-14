from environment.env_advertising import Advertising
from environment.env_pricing import Pricing
from environment.env_tmc2007 import tmc2007
from environment.env_yeast import yeast
from environment.env_toy import ToyEnvironment
from environment.env_scene import scene
from environment.env_discrete_synthetic import discrete_synthetic
from environment.env_multiclass import Multiclass

from estimator.is_estimator import ImportanceSamplingEstimator
from estimator.mis_estimator import MultipleImportanceSamplingEstimator
from estimator.mixture_estimator import MixtureEstimator
from estimator.sis_estimator import SequentialImportanceSamplingEstimator
from estimator.multi_mixt_estimator import MultiMixtureEstimator
from estimator.random_mixture_estimator import RandomMixtureEstimator
from estimator.sequential_mixture_estimator import SequentialMixtureEstimator


from policy.continuous_policy import ContinuousPolicy
from policy.discrete_policy import DiscretePolicy
from policy.multiclass_policy import MulticlassPolicy

import numpy as np
from scipy.stats import norm
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.preprocessing import add_dummy_feature


env_dico = {
    "advertising": Advertising,
    "pricing": Pricing,
    "tmc2007": tmc2007,
    "yeast": yeast,
    "toy_env": ToyEnvironment,
    "scene": scene,
    "discrete_synthetic": discrete_synthetic,
    "synthetic_20_5": Multiclass,
    "synthetic_50_5": Multiclass,
    "synthetic_20_3": Multiclass,
    "synthetic_50_3": Multiclass,
    "iris": Multiclass,
    "wine": Multiclass,
    "breast_cancer": Multiclass,
}


def get_env_by_name(name, random_seed=42):
    return env_dico[name](name=name, random_seed=random_seed)


def uniform_split(total_samples, M, n_0):
    return [total_samples // M] * M


def gaussian_split(total_samples, M, n_0):
    # Generate M points from a Gaussian distribution

    x = np.linspace(-3, 3, M + 1)  # M+1 points to create M intervals

    cdf_values = norm.cdf(x)  # Get the CDF values for these points
    cdf_values = cdf_values - cdf_values[0]  # Normalize to start from 0
    cdf_values = cdf_values / cdf_values[-1]  # Normalize to end at 1
    split_points = np.diff(cdf_values)  # Get the differences to create intervals
    return (split_points * total_samples).astype(int)


def doubling_split(total_samples, M, n_0):
    return [n_0 * 2**i for i in range(M)]


def linear_split(total_samples, M, n_0):
    # Start with arithmetic sequence 1, 2, 3, ..., M
    seq = np.arange(1, M + 1)

    # Scale to sum exactly total_samples
    scaled_seq = seq * (total_samples / seq.sum())

    # Take the integer floor of the scaled sequence
    int_seq = np.floor(scaled_seq).astype(int)

    # Adjust for rounding errors to match exactly total_samples
    diff = total_samples - int_seq.sum()

    # Add the difference to the largest elements incrementally
    for i in range(diff):
        int_seq[-(i + 1)] += 1

    # Ensure the length of the array is M
    if len(int_seq) < M:
        int_seq = np.append(int_seq, [0] * (M - len(int_seq)))

    # Ensure the sum of the array is total_samples
    if int_seq.sum() != total_samples:
        diff = total_samples - int_seq.sum()
        int_seq[-1] += diff

    return int_seq


def find_max_x(y, M):
    x = 0
    while (x + 1) * (2 ** (M - 1)) < y:

        x += 1
    return x


def split_method(method, total_samples, M, n_0, dataset):
    if dataset.name in [
        "tmc2007",
        "yeast",
        "scene",
        "discrete_synthetic",
        "synthetic_50_5",
        "synthetic_20_5",
        "synthetic_50_3",
        "synthetic_20_3",
        "iris",
        "wine",
        "breast_cancer",
    ]:
        if method == "uniform":
            return uniform_split(dataset.n_samples, M, n_0)

        elif method == "gaussian":
            return gaussian_split(dataset.n_samples, M, n_0)
        elif method == "doubling":
            x = find_max_x(dataset.n_samples, M)
            samples = [dataset.n_samples]
            for _ in range(M):
                samples += [int(samples[-1] / 2)]
            m = sorted([_ for _ in samples if _ > x])
            return np.r_[m[0], np.array(m[1:]) - np.array(m[:-1])]

        elif method == "linear_split":
            return linear_split(dataset.n_samples, M, n_0)

        else:
            raise ValueError("Unknown split method")

    else:

        if method == "uniform":
            return uniform_split(total_samples, M, n_0)
        elif method == "gaussian":
            return gaussian_split(total_samples, M, n_0)
        elif method == "doubling":
            return doubling_split(total_samples, M, n_0)
        elif method == "linear_split":
            return linear_split(total_samples, M, n_0)
        else:
            raise ValueError("Unknown split method")


dic_estimator = {
    "mis": MultipleImportanceSamplingEstimator,
    "is": ImportanceSamplingEstimator,
    "sis": SequentialImportanceSamplingEstimator,
    "mixt": MixtureEstimator,
    "multi_mixt": MultiMixtureEstimator,
    "r_mixt": RandomMixtureEstimator,
    "sr_mixt": SequentialMixtureEstimator,}


def get_estimator_by_name(name):
    return dic_estimator[name]


policy_dic = {
    "continuous": ContinuousPolicy,
    "discrete": DiscretePolicy,
    "multiclass": MulticlassPolicy,
}


def get_policy_from_type(name):
    return policy_dic[name]


def verify_settings(settings):
    if settings["env_name"] in ["pricing", "advertising", "toy_env"]:
        if settings["policy_type"] != "continuous":
            raise ValueError(
                "For 'pricing' or 'advertising' environments, the policy type should always be 'continuous'."
            )

    if settings["policy_type"] == "continuous":
        if settings["pdf_type"] not in ["log_normal", "normal"]:
            raise ValueError(
                "For 'continuous' policy type, the pdf_type should always be either 'log_normal' or 'normal'."
            )
    if settings["policy_type"] == "discrete":
        settings["pdf_type"] = "discrete"
    if settings["policy_type"] == "multiclass":
        settings["pdf_type"] = "multiclass"


def assessing_list_samples(env, list_samples):
    if env.name == "pricing" or env.name == "advertising" or env.name == "toy_env":
        return list_samples
    else:
        if env.X_train is None:
            raise ValueError(
                "env.X_train is None. Ensure that the data is properly loaded."
            )

        if list_samples is None:
            raise ValueError(
                "list_samples is None. Ensure that the list of samples is properly generated."
            )
        return list_samples
