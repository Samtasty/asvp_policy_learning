import os
import sys
import argparse
import copy
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import pandas as pd
import ipdb

# Add base directory to system path (adjust path as needed)
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

# Import the experiment function (assumed defined in experiments.py)
from experiments import experiment

def ensure_dir(directory):
    """Ensure that the specified directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)

def run_experiment_for_estimator(estimator, dataset_name, args, kl_reg):
    """
    Run experiments for one estimator type with a given kl_reg value.

    Args:
        estimator (str): Estimator type.
        dataset_name (str): Dataset name.
        args (Namespace): Parsed arguments.
        kl_reg (float): KL regularization value.

    Returns:
        tuple: (mean_losses, std_losses) over rollouts.
    """
    local_args = copy.deepcopy(args)
    local_args.kl_reg = kl_reg
    local_args.env_name = dataset_name
    local_args.estimator = estimator

    def run_experiment(random_seed):
        exp_args = copy.deepcopy(local_args)
        exp_args.seed = random_seed
        return experiment(args=exp_args)

    histories = Parallel(n_jobs=-1)(
        delayed(run_experiment)(seed) for seed in range(10, 20, 2)
    )

    losses = []
    for history in histories:
        if hasattr(history, "online_loss"):
            online_loss = np.array(history.online_loss)
            if online_loss.ndim == 0:  # If scalar, convert to 1D array
                online_loss = np.array([online_loss])
            losses.append(online_loss)
        else:
            print(f"Warning: No online_loss for {estimator}, kl_reg={kl_reg}")
            losses.append(np.zeros(args.M))

    # Debugging: Print shapes of all losses
    print("Loss shapes:", [type(loss) for loss in losses])

    losses = np.array(losses, dtype=object)  # Use dtype=object to handle inhomogeneous shapes
    ipdb.set_trace()
    if losses.size == 0:
        print(f"Error: Empty losses for {estimator}, kl_reg={kl_reg}")
        return np.zeros(args.M), np.zeros(args.M)
    mean_losses = np.mean(losses, axis=0)
    std_losses = np.std(losses, axis=0)
    return mean_losses, std_losses

def get_parser():
    """Define and return the argument parser."""
    parser = argparse.ArgumentParser(description="Run experiments with KL regularization.")
    parser.add_argument("--policy_type", default="discrete", choices=["discrete", "continuous", "multiclass"])
    parser.add_argument("--contextual_modelling", default="linear", choices=["linear", "polynomial"])
    parser.add_argument(
    "--grid_type",
    default="kl",
    choices=["kl", "variance"],
    help="Type of grid search to perform: 'kl' for kl_reg grid, 'variance' for lambda_ grid."
)
    parser.add_argument(
    "--lambda_grid",
    type=str,
    default="1e-5,1e-4,1e-3,1e-2,1e-1",
    help="Comma-separated list of lambda values for variance penalty grid search."
)

    parser.add_argument("--lambda_", type=float, default=1e-4)
    parser.add_argument("--kl_penalty", action="store_true")
    parser.add_argument("--variance_penalty", action="store_true")
    parser.add_argument("--data", default="geometrical", choices=["geometrical", "other"])
    parser.add_argument("--epsilon", type=float, default=0)
    parser.add_argument("--clipping_parameter", type=float, default=1e-3)
    parser.add_argument("--split", default="doubling", choices=["doubling", "uniform", "gaussian", "linear_split"])
    parser.add_argument("--validation", type=bool, default=False)
    parser.add_argument("--kl_reg_grid", type=str, default="0.0,0.001,0.01,0.1,1")

    parser.add_argument("--n_0", type=int, default=100)
    parser.add_argument("--M", type=int, default=10)
    parser.add_argument("--estimators", default="is,sis,mis,mixt,multi_mixt")
    parser.add_argument("--env_name", default=None, choices=["yeast", "tmc2007", "scene", "discrete_synthetic", "pricing", "advertising", "toy_env", "multiclass"])
    parser.add_argument("--pdf_type", type=str, default=None)
    parser.add_argument("--display", action="store_true")
    return parser

def main():
    parser = get_parser()
    args = parser.parse_args()
    if args.grid_type == "kl":
        grid_values = np.array([float(x) for x in args.kl_reg_grid.split(",")])
    elif args.grid_type == "variance":
        grid_values = np.array([float(x) for x in args.lambda_grid.split(",")])
    else:
        raise ValueError("Unknown grid_type!")

    estimator_list = args.estimators.split(",")

    if args.env_name:
        dataset_list = [args.env_name]
    else:
        if args.policy_type == "continuous":
            dataset_list = ["pricing", "advertising", "toy_env"]
        elif args.policy_type == "discrete":
            dataset_list = ["yeast", "tmc2007", "scene", "discrete_synthetic"]
        elif args.policy_type == "multiclass":
            dataset_list = ["synthetic_50_5","synthetic_20_5","synthetic_50_3","synthetic_20_3","iris","wine","breast_cancer"]
        else:
            dataset_list = []

    estimator_list = args.estimators.split(",")  

    color_dict = {"is": "blue", "sis": "orange", "mis": "green", "mixt": "red", "multi_mixt": "purple"}
    marker_dict = {0.0: "o", 0.001: "s", 0.01: "^", 0.1: "d", 1.0: "x"}

    results = []

    for dataset in dataset_list:
        plt.figure(figsize=(28, 15), dpi=150)
        plt.title(f"Online Loss Curves for {dataset}")

        for estimator in estimator_list:
            for grid_value in grid_values:
                local_args = copy.deepcopy(args)
                if args.grid_type == "kl":
                    local_args.kl_reg = grid_value
                elif args.grid_type == "variance":
                    local_args.lambda_ = grid_value
                
                mean_losses, std_losses = run_experiment_for_estimator(
                    estimator, dataset, local_args, grid_value
                )
                rollouts = np.arange(1, len(mean_losses) + 1)
                color = color_dict.get(estimator, "black")
                marker = marker_dict.get(grid_value, "o")
                label = f"{estimator} ({args.grid_type}={grid_value})"

                plt.plot(rollouts, mean_losses, color=color, marker=marker, linestyle="-", markersize=8, linewidth=2, label=label)
                plt.fill_between(rollouts, mean_losses - std_losses, mean_losses + std_losses, color=color, alpha=0.1)

                for rollout, loss in zip(rollouts, mean_losses):
                    results.append({
                        "Dataset": dataset,
                        "Estimator": estimator,
                        args.grid_type: grid_value,  # Use the variable as the key
                        "Rollout": rollout,
                        "Loss": loss,
                    })


        plt.xlabel("Rollouts", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10, framealpha=1)
        plt.tight_layout()

        figures_dir = os.path.join("figures", dataset)
        ensure_dir(figures_dir)
        figure_filename = f"{args.split}_{args.n_0}_{dataset}_estimators_{args.grid_type}_curves.pdf"
        plt.savefig(os.path.join(figures_dir, figure_filename), bbox_inches="tight")

        if args.display:
            plt.show()
        plt.close()

    output_dir = os.path.join("results", args.grid_type)
    ensure_dir(output_dir)
    df_results = pd.DataFrame(results)
    output_file = os.path.join(output_dir, f"loss_results_{args.grid_type}_{args.policy_type}.csv")
    df_results.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()


