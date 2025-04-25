import os
import sys
import argparse
import copy
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# Add base directory to system path (adjust path as needed)
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

# Import the experiment function (assumed defined in experiments.py)
from experiments import experiment
import pandas as pd


def ensure_dir(directory):
    """Ensure that the specified directory exists."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def run_experiment_for_estimator(estimator, dataset_name, args, kl_reg):
    """
    Run experiments for one estimator type with a given kl_reg value.

    Args:
        estimator (str): Estimator type (e.g., "is", "sis", "mis", "mixt", "multi_mixt").
        dataset_name (str): Name of the dataset/environment.
        args (Namespace): Parsed command-line arguments.
        kl_reg (float): KL regularization value to use.

    Returns:
        tuple: (mean_losses, std_losses) over rollouts.
    """
    # Create a local copy of args and set parameters
    local_args = copy.deepcopy(args)
    local_args.kl_reg = kl_reg
    local_args.env_name = dataset_name
    local_args.estimator = estimator
    local_args.kl_penalty = args.kl_penalty  # Ensure kl_penalty is passed

    def run_experiment(random_seed):
        exp_args = copy.deepcopy(local_args)
        exp_args.seed = random_seed
        return experiment(args=exp_args)

    # Run experiments in parallel
    histories = Parallel(n_jobs=-1)(
        delayed(run_experiment)(seed) for seed in range(10, 20, 2)
    )

    # Extract and validate losses
    losses = []
    for history in histories:
        if hasattr(history, "online_loss"):
            losses.append(history.online_loss)
        else:
            print(
                f"Warning: No online_loss in history for {estimator}, kl_reg={kl_reg}"
            )
            losses.append(np.zeros(args.M))  # Fallback

    losses = np.array(losses)
    if losses.size == 0:
        print(f"Error: Empty losses for {estimator}, kl_reg={kl_reg}")
        return np.zeros(args.M), np.zeros(args.M)

    mean_losses = np.mean(losses, axis=0)
    std_losses = np.std(losses, axis=0)
    return mean_losses, std_losses


def get_parser():
    """Define and return the argument parser."""
    parser = argparse.ArgumentParser(
        description="Plot online loss curves for multiple estimators and different kl_reg values."
    )
    parser.add_argument(
        "--policy_type",
        default="discrete",
        choices=["discrete", "continuous", "multiclass"],
        help="policy type",
    )
    parser.add_argument(
        "--contextual_modelling",
        type=str,
        default="linear",
        choices=["linear", "polynomial"],
        help="Type of contextual modelling to use.",
    )
    parser.add_argument("--lambda_", type=float, default=1e-4, help="lambda value")
    parser.add_argument("--kl_penalty", type=int, default=True, help="KL penalty flag")  # Ensure this is defined
    parser.add_argument(
        "--variance_penalty", action="store_true", help="variance penalty flag"
    )
    parser.add_argument(
        "--data",
        default="geometrical",
        choices=["geometrical", "other"],
        help="data type",
    )

    parser.add_argument("--epsilon", type=float, default=0, help="epsilon value")
    parser.add_argument(
        "--clipping_parameter",
        nargs="?",
        type=float,
        default=1e-3,
        help="clipping parameter",
    )
    parser.add_argument(
        "--split",
        default="doubling",
        choices=["doubling", "uniform", "gaussian", "linear_split"],
        help="split type",
    )
    parser.add_argument(
        "--validation",
        nargs="?",
        type=bool,
        default=False,
        help="validation flag",
    )
    parser.add_argument(
        "--kl_reg_grid",
        type=str,
        default="0.0,0.001,0.01,0.1",
        help="Comma-separated list of kl_reg values to test",
    )
    parser.add_argument(
        "--n_0", type=int, default=100, help="initial number of samples"
    )
    parser.add_argument("--M", type=int, default=10, help="number of rollouts")
    parser.add_argument(
        "--estimators",
        default="is,sis,mis,mixt,multi_mixt",
        help="comma-separated list of estimator types to plot",
    )
    parser.add_argument(
        "--env_name",
        default="yeast",
        choices=[
            "yeast",
            "tmc2007",
            "scene",
            "discrete_synthetic",
            "pricing",
            "advertising",
            "toy_env",
            "multiclass",
        ],
        help="environment name",
    )
    parser.add_argument("--pdf_type", type=str, default=None, help="PDF type")
    parser.add_argument("--display", action="store_true", help="display flag")
    return parser


# Define dataset_list globally based on policy type
parser = get_parser()
args, _ = parser.parse_known_args()

if args.policy_type == "continuous":
    dataset_list = ["pricing", "advertising", "toy_env"]
elif args.policy_type == "discrete":
    dataset_list = ["yeast", "tmc2007", "scene", "discrete_synthetic"]
elif args.policy_type == "multiclass":
    dataset_list = ["multiclass"]
else:
    dataset_list = []


def main():
    parser = get_parser()
    args = parser.parse_args()

    # Convert the kl_reg grid into a numpy array of floats
    kl_reg_grid = np.array([float(x) for x in args.kl_reg_grid.split(",")])
    estimator_list = args.estimators.split(",")

    # Define colors and markers
    color_dict = {
        "is": "blue",
        "sis": "orange",
        "mis": "green",
        "mixt": "red",
        "multi_mixt": "purple",
    }
    marker_dict = {0.0: "o", 0.001: "s", 0.01: "^", 0.1: "d", 1.0: "x"}

    # For each dataset, run experiments and plot all estimator curves
    for dataset in dataset_list:
        plt.figure(figsize=(12, 8), dpi=150)
        plt.title(
            f"Online Loss Curves for {dataset}\nMultiple Estimators & KL Regularization"
        )

        for estimator in estimator_list:
            for kl_reg in kl_reg_grid:
                print(f"\nRunning {estimator} on {dataset} with kl_reg = {kl_reg}")
                try:
                    mean_losses, std_losses = run_experiment_for_estimator(
                        estimator, dataset, args, kl_reg
                    )

                    if mean_losses is None or len(mean_losses) == 0:
                        print(
                            f"Warning: Empty results for {estimator}, kl_reg={kl_reg}"
                        )
                        continue

                    rollouts = np.arange(1, len(mean_losses) + 1)
                    color = color_dict.get(estimator, "black")
                    marker = marker_dict.get(kl_reg, "o")
                    label = f"{estimator} (kl={kl_reg})"

                    # Plot main curve
                    plt.plot(
                        rollouts,
                        mean_losses,
                        color=color,
                        marker=marker,
                        linestyle="-",
                        markersize=8,
                        linewidth=2,
                        label=label,
                    )

                    # Plot error band
                    plt.fill_between(
                        rollouts,
                        mean_losses - std_losses,
                        mean_losses + std_losses,
                        color=color,
                        alpha=0.1,
                    )

                except Exception as e:
                    print(
                        f"Error processing {estimator} with kl_reg={kl_reg}: {str(e)}"
                    )
                    continue

        plt.xlabel("Rollouts", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.grid(True, alpha=0.3)

        # Adjust legend
        handles, labels = plt.gca().get_legend_handles_labels()
        if handles:
            plt.legend(
                handles,
                labels,
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                fontsize=10,
                framealpha=1,
            )
            plt.tight_layout()

        # Save the figure
        figures_dir = os.path.join("figures", dataset)
        ensure_dir(figures_dir)
        figure_filename = (
            f"{args.policy_type}_{args.n_0}_{dataset}_estimators_kl_curves.pdf"
        )
        plt.savefig(os.path.join(figures_dir, figure_filename), bbox_inches="tight")

        if args.display:
            plt.show()
        plt.close()


if __name__ == "__main__":
    main()

    # Create a DataFrame to store the results
    results = []

    for dataset in ["pricing", "advertising", "toy_env"]:
        for estimator in ["is", "sis", "mis", "mixt", "multi_mixt"]:
            for kl_reg in [0.0, 0.001, 0.01, 0.1]:
                print(f"Processing {estimator} on {dataset} with kl_reg = {kl_reg}")
                try:
                    mean_losses, std_losses = run_experiment_for_estimator(
                        estimator, dataset, args, kl_reg
                    )

                    if mean_losses is None or len(mean_losses) == 0:
                        print(
                            f"Warning: Empty results for {estimator}, kl_reg={kl_reg}"
                        )
                        continue

                    for rollout, loss in enumerate(mean_losses, start=1):
                        results.append(
                            {
                                "Dataset": dataset,
                                "Estimator": estimator,
                                "KL_Reg": kl_reg,
                                "Rollout": rollout,
                                "Loss": loss,
                            }
                        )
                except Exception as e:
                    print(
                        f"Error processing {estimator} with kl_reg={kl_reg}: {str(e)}"
                    )
                    continue

    # Convert results to a DataFrame
    df_results = pd.DataFrame(results)

    # Save the DataFrame to a CSV file
    output_dir = "results"
    ensure_dir(output_dir)
    output_file = os.path.join(output_dir, "loss_results.csv")
    df_results.to_csv(output_file, index=False)

    print(f"Results saved to {output_file}")

