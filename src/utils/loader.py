from environment.advertising import Advertising
from environment.pricing import Pricing
from environment.tmc2007 import tmc2007
from environment.yeast import yeast

import numpy as np
from scipy.stats import norm
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.preprocessing import add_dummy_feature




env_dico = {"advertising": Advertising, "pricing": Pricing, 'tmc2007/tmc2007': tmc2007, 'yeast/yeast': yeast}


def get_env_by_name(name, random_seed=42):
    return env_dico[name](name=name, random_seed=random_seed)


def uniform_split(total_samples, M,n_0):
    return [total_samples // M] * M

def gaussian_split(total_samples, M,n_0):
    # Generate M points from a Gaussian distribution

    x = np.linspace(-3, 3, M + 1)  # M+1 points to create M intervals

    cdf_values = norm.cdf(x)  # Get the CDF values for these points
    cdf_values = cdf_values - cdf_values[0]  # Normalize to start from 0
    cdf_values = cdf_values / cdf_values[-1]  # Normalize to end at 1
    split_points = np.diff(cdf_values)  # Get the differences to create intervals
    return (split_points * total_samples).astype(int)

def doubling_split(total_samples, M,n_0):
    return [n_0 * 2 ** i for i in range(M)]



def split_method(method,total_samples,M,n_0):
    if method == "uniform":
        return uniform_split(total_samples, M,n_0)
    elif method == "gaussian":
        return gaussian_split(total_samples, M,n_0)
    elif method == "doubling":
        return doubling_split(total_samples, M,n_0)
    else:
        raise ValueError("Unknown split method")