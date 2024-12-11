from experiments import *
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict

base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

def offline_validation_experiments(estimator, dataset_name, args, lambda_grid):

    histories = []
    args.env_name = dataset_name
    args.estimate = estimator
    for random_seed in range(10):
        args.seed = random_seed
        loss_history = experiment(args=args)
        histories.append(loss_history)

    # method
    losses = np.array([history.online_loss for history in histories])
    mean_losses = np.mean(losses, axis=0)
    std_losses = np.std(losses, axis=0)

    # baseline
    baseline_losses = np.array([history.losses_baseline for history in histories])
    mean_baseline_losses = np.mean(baseline_losses, axis=0)
    std_baseline_loss = np.std(baseline_losses, axis=0)

    # skyline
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

        histories = []

        for random_seed in range(10):
            # a posteriori selection
            print("-" * 80)
            print("Seed {}".format(random_seed))
            args.seed = random_seed
            loss_history = experiment(args=args)
            histories.append(loss_history)

        # method
        losses = np.array([history.online_loss for history in histories])
        mean_losses = np.mean(losses, axis=0)
        std_losses = np.std(losses, axis=0)

        # baseline
        baseline_losses = np.array([history.losses_baseline for history in histories])
        mean_baseline_losses = np.mean(baseline_losses, axis=0)
        std_baseline_loss = np.std(baseline_losses, axis=0)

        # skyline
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


lambda_grid = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])


def sis_vs_is_vs_mis_vs_mixt(results, dataset_name, args, lambda_grid):

    # is

    is_losses, is_losses_std, baseline_perf, baseline_std, skyline_perf, skyline_std = (
        a_posteriori_experiments("is", dataset_name, args, lambda_grid)
    )

    # Sis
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

    rollouts = np.arange(1, args.M + 1)
    fig, ax1 = plt.subplots(
        ncols=1,
        constrained_layout=True,
        figsize=(4, 3),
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
    ax1.set_ylabel("Loss")
    ax1.legend(loc="best")

    plt.savefig(
        "losses_sis_vs_is_vs_mis_vs_mixt{}.pdf".format(dataset_name),
        bbox_inches="tight",
    )

    is_perf, is_std = is_losses[-1], is_losses_std[-1]
    sis_perf, sis_std = sis_losses[-1], sis_losses_std[-1]

    results["dataset"] += [dataset_name]
    results["Baseline"] += ["$%.3f \pm %.3f$" % (baseline_perf, baseline_std)]
    results["is"] += ["$%.3f \pm %.3f$" % (is_perf, is_std)]
    results["Sis"] += ["$%.3f \pm %.3f$" % (sis_perf, sis_std)]
    results["Skyline"] += ["$%.3f \pm %.3f$" % (skyline_perf, skyline_std)]

    return results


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
    choices=["discrete", "continuous"],
    help="policy type",
)
parser.add_argument(
    "--estimator",
    nargs="?",
    default="mis",
    choices=["mis", "mixt", "is", "sis"],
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
    choices=["doubling", "uniform", "gaussian"],
    help="split type",
) 
parser.add_argument("--seed", nargs="?", type=int, default=42, help="seed value")
parser.add_argument(
    "--env_name",
    nargs="?",
    default="yeast/yeast",
    choices=["yeast", "pricing", "tmc2007", "advertising"],
    help="environment name",
)
parser.add_argument(
    "--display", nargs="?", type=bool, default=False, help="display flag"
)

args = parser.parse_args()

lambda_grid = np.array([1e-5, 1e-4, 1e-1])


results = defaultdict(list)


if args.policy_type == "continuous":

    for dataset_name in ["pricing", "advertising"]:
        results = sis_vs_is_vs_mis_vs_mixt(results, dataset_name, args, lambda_grid)

    df = pd.DataFrame(data=results)
    df.to_latex(
        "compare_losses_sis_vs_is_vs_mis_vs_mixtm_" + str(args.policy_type) + ".tex",
        index=False,
        column_format="r",
        escape=False,
    )
elif args.policy_type == "discrete":
    

    for dataset_name in ["yeast", "tmc2007"]:
        results = sis_vs_is_vs_mis_vs_mixt(results, dataset_name, args, lambda_grid)

    df = pd.DataFrame(data=results)
    df.to_latex(
        "compare_losses_sis_vs_is_vs_mis_vs_mixt_" + str(args.policy_type) + ".tex",
        index=False,
        column_format="r",
        escape=False,
    )


print("-" * 80)
print(df)
print("-" * 80)
