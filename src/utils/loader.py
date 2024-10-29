from environment.advertising import Advertising
from environment.pricing import Pricing


env_dico = {
    'advertising': Advertising,
    'pricing': Pricing
}


def get_env_by_name(name, random_seed=42):
    return env_dico[name](name=name, random_seed=random_seed)

