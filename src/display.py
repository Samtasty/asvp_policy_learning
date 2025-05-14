import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
from joblib import Parallel, delayed

# Add base directory to system path
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

# Import experiment function (assuming it's defined in experiments.py)
from experiments import experiment

def ensure_dir(directory):
    """Ensure that the specified directory exists, if not, create it."""
    if not os.path.exists(directory):
        os.makedirs(directory)

def offline_validation_experiments(estimator, dataset_name, args, lambda_grid):
    args.env_name = dataset_name
    args.estimate = estimator

    # Define a function to run the experiment for a single random seed
    def run_experiment(random_seed):
        args.seed = random_seed
        return experiment(args=args)

    # Parallelize the loop over random_seed
    histories = Parallel(n_jobs=-1)(delayed(run_experiment)(random_seed) for random_seed in range(60,80,2))

    # Process results
    losses = np.array([history.online_loss for history in histories])
    mean_losses = np.mean(losses, axis=0)
    std_losses = np.std(losses, axis=0)

    baseline_losses = np.array([history.losses_baseline for history in histories])
    mean_baseline_losses = np.mean(baseline_losses, axis=0)
    std_baseline_loss = np.std(baseline_losses, axis=0)

    skyline_losses = np.array([history.losses_skyline for history in histories])
    mean_skyline_losses = np.mean(skyline_losses, axis=0)
    std_skyline_loss = np.std(skyline_losses, axis=0)

    baseline_perf, baseline_std = mean_baseline_losses[-1], std_baseline_loss[-1]
    skyline_perf, skyline_std = mean_skyline_losses[-1], std_skyline_loss[-1]

    return (
        mean_losses,
        std_losses,
        baseline_perf,
        baseline_std,
        skyline_perf,
        skyline_std,
    )

def a_posteriori_experiments(estimator, dataset_name, args, lambda_grid):
    losses_mean = None
    losses_std = None
    best_loss = np.inf
    print("-" * 80)
    print("BKCUB experiment, dataset {}".format(dataset_name))

    for lbd in lambda_grid:
        print("-" * 80)
        print("Lambda {}".format(lbd))
        args.lambda_ = lbd
        args.env_name = dataset_name
        args.estimator = estimator

        # Define a function to run the experiment for a single random seed
        def run_experiment(random_seed):
            args.seed = random_seed
            return experiment(args=args)

        # Parallelize the loop over random_seed
        histories = Parallel(n_jobs=-1)(delayed(run_experiment)(random_seed) for random_seed in range(60,80,2))

        # Process results
        losses = np.array([history.online_loss for history in histories])
        mean_losses = np.mean(losses, axis=0)
        std_losses = np.std(losses, axis=0)

        baseline_losses = np.array([history.losses_baseline for history in histories])
        mean_baseline_losses = np.mean(baseline_losses, axis=0)
        std_baseline_loss = np.std(baseline_losses, axis=0)

        skyline_losses = np.array([history.losses_skyline for history in histories])
        mean_skyline_losses = np.mean(skyline_losses, axis=0)
        std_skyline_loss = np.std(skyline_losses, axis=0)

        lbd_loss = np.squeeze(mean_losses)[-1]

        if lbd_loss < best_loss:
            best_loss = lbd_loss
            losses_mean = mean_losses
            losses_std = std_losses

    baseline_perf, baseline_std = mean_baseline_losses[-1], std_baseline_loss[-1]
    skyline_perf, skyline_std = mean_skyline_losses[-1], std_skyline_loss[-1]

    return (
        losses_mean,
        losses_std,
        baseline_perf,
        baseline_std,
        skyline_perf,
        skyline_std,
    )

def sis_vs_is_vs_mis_vs_mixt_vs_multimixt(results, dataset_name, args, lambda_grid):
    # IS
    is_losses, is_losses_std, baseline_perf, baseline_std, skyline_perf, skyline_std = (
        a_posteriori_experiments("is", dataset_name, args, lambda_grid)
    )

    # SIS
    sis_losses, sis_losses_std, _, _, _, _ = a_posteriori_experiments(
        "sis", dataset_name, args, lambda_grid
    )

    # MIS
    mis_losses, mis_losses_std, _, _, _, _ = a_posteriori_experiments(
        "mis", dataset_name, args, lambda_grid
    )

    # MIXT
    mixt_losses, mixt_losses_std, _, _, _, _ = a_posteriori_experiments(
        "mixt", dataset_name, args, lambda_grid
    )

    multi_mixt_losses, multi_mixt_losses_std, _, _, _, _ = a_posteriori_experiments(
        "multi_mixt", dataset_name, args, lambda_grid
    )

    #RANDOM

    rdm_mixt_losses, rdm_mixt_losses_std, _, _, _, _ = a_posteriori_experiments(
        "r_mixt", dataset_name, args, lambda_grid
    )    


    # Ensure rollouts array has the same length as the loss arrays
    num_rollouts = len(is_losses)
    rollouts = np.arange(1, num_rollouts + 1)

    fig, ax1 = plt.subplots(
        ncols=1,
        constrained_layout=True,
        figsize=(14, 9),
        dpi=100,
        facecolor="w",
        edgecolor="k",
    )
    title = dataset_name
    ax1.set_title(title)
    ax1.set_xlabel("Rollouts $m$")
    ax1.plot(rollouts, is_losses, "o-", color="blue", label="IS")
    ax1.fill_between(
        rollouts,
        is_losses - is_losses_std,
        is_losses + is_losses_std,
        alpha=0.25,
        color="blue",
    )
    ax1.plot(rollouts, sis_losses, "o-", color="orange", label="SIS")
    ax1.fill_between(
        rollouts,
        sis_losses - sis_losses_std,
        sis_losses + sis_losses_std,
        alpha=0.25,
        color="orange",
    )
    ax1.plot(rollouts, mis_losses, "o-", color="green", label="MIS")
    ax1.fill_between(
        rollouts,
        mis_losses - mis_losses_std,
        mis_losses + mis_losses_std,
        alpha=0.25,
        color="green",
    )
    ax1.plot(rollouts, mixt_losses, "o-", color="red", label="MIXT")
    ax1.fill_between(
        rollouts,
        mixt_losses - mixt_losses_std,
        mixt_losses + mixt_losses_std,
        alpha=0.25,
        color="red",
    )
    ax1.plot(rollouts, multi_mixt_losses, "o-", color="purple", label="MULTI-MIXT")
    ax1.fill_between(
        rollouts,
        multi_mixt_losses - multi_mixt_losses_std,
        multi_mixt_losses + multi_mixt_losses_std,
        alpha=0.25,
        color="purple",
    )
    ax1.plot(rollouts, rdm_mixt_losses, "o-", color="black", label="RDM-MIXT")
    ax1.fill_between(
        rollouts,
        rdm_mixt_losses - rdm_mixt_losses_std,
        rdm_mixt_losses + rdm_mixt_losses_std,
        alpha=0.25,
        color="black",
    )
    ax1.set_ylabel("Loss")
    ax1.legend(loc="best")

    # Ensure the figures directory exists
    figures_dir = os.path.join("figures",args.policy_type, dataset_name)
    ensure_dir(figures_dir)

    # Save the figure with relevant information in the filename
    figure_filename = f"{args.split}_{args.n_0}_{args.M}_{dataset_name}.pdf"
    figure_path = os.path.join(figures_dir, figure_filename)
    plt.savefig(figure_path, bbox_inches="tight")
    plt.close()

    is_perf, is_std = is_losses[-1], is_losses_std[-1]
    sis_perf, sis_std = sis_losses[-1], sis_losses_std[-1]
    mis_perf, mis_std = mis_losses[-1], mis_losses_std[-1]
    mixt_perf, mixt_std = mixt_losses[-1], mixt_losses_std[-1]
    multi_mixt_perf, multi_mixt_std = multi_mixt_losses[-1], multi_mixt_losses_std[-1]
    rdm_mixt_perf, rdm_mixt_std = rdm_mixt_losses[-1], rdm_mixt_losses_std[-1]

    results["dataset"] += [dataset_name]
    results["Baseline"] += ["$%.3f \pm %.3f$" % (baseline_perf, baseline_std)]
    results["is"] += ["$%.3f \pm %.3f$" % (is_perf, is_std)]
    results["Sis"] += ["$%.3f \pm %.3f$" % (sis_perf, sis_std)]
    results["Mis"] += ["$%.3f \pm %.3f$" % (mis_perf, mis_std)]
    results["Mixt"] += ["$%.3f \pm %.3f$" % (mixt_perf, mixt_std)]
    results["MultiMixt"] += ["$%.3f \pm %.3f$" % (multi_mixt_perf, multi_mixt_std)]
    results["RDM-Mixt"] += ["$%.3f \pm %.3f$" % (multi_mixt_perf, multi_mixt_std)]
    results["Skyline"] += ["$%.3f \pm %.3f$" % (skyline_perf, skyline_std)]

    return results

# Main script
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run scripts for the evaluation of methods"
    )
    parser.add_argument(
        "--n_0", nargs="?", type=int, default=100, help="initial number of samples"
    )
    parser.add_argument(
        "--policy_type",
        nargs="?",
        default="discrete",
        choices=["discrete", "continuous","multiclass"],
        help="policy type",
    )
    parser.add_argument(
        "--estimator",
        nargs="?",
        default="mis",
        choices=["mis", "mixt", "is", "sis",'multi_mixt','r_mixt'],
        help="estimator type",
    )
    parser.add_argument(
        "--contextual_modelling",
        nargs="?",
        default="linear",
        choices=["linear", "polynomial"],
        help="contextual modelling type",
    )
    parser.add_argument(
        "--data",
        nargs="?",
        default="geometrical",
        choices=["geometrical", "other"],
        help="data type",
    )
    parser.add_argument("--M", nargs="?", type=int, default=5, help="number of splits")
    parser.add_argument(
        "--validation", nargs="?", type=bool, default=False, help="validation flag"
    )
    parser.add_argument("--pdf_type", nargs="?", default=None, help="PDF type")
    parser.add_argument("--epsilon", nargs="?", type=float, default=0, help="epsilon value")
    parser.add_argument(
        "--clipping_parameter",
        nargs="?",
        type=float,
        default=1e-3,
        help="clipping parameter",
    )
    parser.add_argument(
        "--lambda_", nargs="?", type=float, default=1e-4, help="lambda value"
    )
    parser.add_argument(
        "--variance_penalty",
        nargs="?",
        type=bool,
        default=True,
        help="variance penalty flag",
    )
    parser.add_argument(
        "--split",
        nargs="?",
        default="doubling",
        type=str,
        choices=["doubling", "uniform", "gaussian","linear_split"],
        help="split type",
    )
    parser.add_argument("--seed", nargs="?", type=int, default=42, help="seed value")
    parser.add_argument(
        "--env_name",
        nargs="?",
        default="yeast/yeast",
        choices=["yeast", "pricing", "tmc2007", "advertising", "toy_env","scene",'discrete_synthetic'],
        help="environment name",
    )
    parser.add_argument(
        "--display", nargs="?", type=bool, default=False, help="display flag"
    )

    parser.add_argument(
        "--kl_reg",
        nargs="?",
        type=float,
        default=0.01,
        help="KL regularization parameter",
    )

    parser.add_argument(
        "--kl_penalty",
        action="store_true",  # Use store_false to disable KL penalty
        help="Disable KL penalty (default: True).",
    )
    args = parser.parse_args()

    lambda_grid = np.array([1e-5])
    results = defaultdict(list)

    if args.policy_type == "continuous":
        results_list = Parallel(n_jobs=-1)(
            delayed(sis_vs_is_vs_mis_vs_mixt_vs_multimixt)(results, dataset_name, args, lambda_grid)
            for dataset_name in ["pricing", "advertising","toy_env"]
        )
        # Combine results
        for result in results_list:
            results.update(result)

    if args.policy_type == "discrete":
        results_list = Parallel(n_jobs=-1)(
            delayed(sis_vs_is_vs_mis_vs_mixt_vs_multimixt)(results, dataset_name, args, lambda_grid)
            for dataset_name in ["yeast", "tmc2007",'scene','discrete_synthetic']
        )
        # Combine results
        for result in results_list:
            results.update(result)

    elif args.policy_type == "multiclass":
        results_list = Parallel(n_jobs=-1)(
            delayed(sis_vs_is_vs_mis_vs_mixt_vs_multimixt)(results, dataset_name, args, lambda_grid)
            for dataset_name in [ "synthetic_50_5","synthetic_20_5","synthetic_50_3", "synthetic_20_3","iris","wine","breast_cancer"]
        )
        # Combine results
        for result in results_list:
            results.update(result)



    # Ensure the dataframes directory exists
    dataframes_dir = "dataframes"
    ensure_dir(dataframes_dir)

    # Save the dataframe with relevant information in the filename
    dataframe_filename = f"{args.split}_{args.n_0}_{args.M}_{args.policy_type}.tex"
    dataframe_path = os.path.join(dataframes_dir, dataframe_filename)
    df = pd.DataFrame(data=results)
    df.to_latex(dataframe_path, index=False, column_format="r", escape=False)

    print("-" * 80)
    print(df)
    print("-" * 80)