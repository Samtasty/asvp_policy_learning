import os
import sys
import argparse
import copy
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
from joblib import Parallel, delayed

# Add base directory to system path
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)

# Import the experiment function
from experiments import experiment

def ensure_dir(directory):
    """Ensure that the specified directory exists; if not, create it."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def run_grid_experiment(estimator, dataset, args, param_name, param_value):
    """
    Run the experiment for given estimator, dataset, and one grid value (kl_reg or lambda_).
    Returns (mean_losses, std_losses, baseline_perf, baseline_std, skyline_perf, skyline_std).
    """
    local_args = copy.deepcopy(args)
    setattr(local_args, param_name, param_value)
    local_args.env_name = dataset
    local_args.estimator = estimator
    # Set penalty flags based on grid parameter
    if param_name == "kl_reg":
        local_args.kl_penalty = True
        local_args.variance_penalty = False
    elif param_name == "lambda_":
        local_args.variance_penalty = True
        local_args.kl_penalty = False

    def _run(seed):
        local_args.seed = seed
        return experiment(args=local_args)

    histories = Parallel(n_jobs=-1)(delayed(_run)(s) for s in range(60, 80, 2))

    # Collect online losses, baseline, skyline into lists
    online_lists = [np.atleast_1d(h.online_loss) for h in histories]
    base_lists = [np.atleast_1d(h.losses_baseline) for h in histories]
    sky_lists = [np.atleast_1d(h.losses_skyline) for h in histories]

    # Verify uniform lengths
    lengths = [lst.shape[0] for lst in online_lists]
    if len(set(lengths)) > 1:
        print(f"Warning: varying online_loss lengths for estimator={estimator}, dataset={dataset}, {param_name}={param_value}: {lengths}")
    # Determine max rollout length
    max_len = max(lst.shape[0] for lst in online_lists)
    n_runs = len(online_lists)

    # Initialize arrays with NaN for padding
    losses_arr = np.full((n_runs, max_len), np.nan)
    base_arr = np.full((n_runs, max_len), np.nan)
    sky_arr = np.full((n_runs, max_len), np.nan)

    # Fill arrays
    for idx, (ol, bl, sl) in enumerate(zip(online_lists, base_lists, sky_lists)):
        l = ol.shape[0]
        losses_arr[idx, :l] = ol
        base_arr[idx, :l] = bl
        sky_arr[idx, :l] = sl

    # Compute stats ignoring NaNs
    mean_losses = np.nanmean(losses_arr, axis=0)
    std_losses = np.nanstd(losses_arr, axis=0)
    baseline_perf = np.nanmean(base_arr[:, -1])
    baseline_std = np.nanstd(base_arr[:, -1])
    skyline_perf = np.nanmean(sky_arr[:, -1])
    skyline_std = np.nanstd(sky_arr[:, -1])

    return mean_losses, std_losses, baseline_perf, baseline_std, skyline_perf, skyline_std


def main():
    parser = argparse.ArgumentParser(description="Grid search experiments over KL or variance penalties")
    parser.add_argument("--policy_type", default="discrete",
                        choices=["discrete", "continuous", "multiclass"],
                        help="Policy type determines default datasets")
    parser.add_argument("--estimators", nargs='+', default=None,
                        choices=["is","sis","mis","mixt","multi_mixt","r_mixt","sr_mixt"],
                        help="Estimators to run; default: all")
    parser.add_argument("--datasets", nargs='+', default=None,
                        choices=[
                            "yeast","pricing","tmc2007","advertising","toy_env","scene","discrete_synthetic",
                            "synthetic_50_5","synthetic_20_5","synthetic_50_3","synthetic_20_3",
                            "iris","wine","breast_cancer"
                        ],
                        help="Datasets to run; default: based on policy_type")
    parser.add_argument("--grid_type", default="kl",
                        choices=["kl","variance"],
                        help="Type of grid search: 'kl' uses kl_reg grid; 'variance' uses lambda grid")
    parser.add_argument("--kl_reg_values", type=str,
                        default="0.0,0.001,0.01,0.1,1.0",
                        help="Comma-separated KL regularization values for grid")
    parser.add_argument("--lambda_values", type=str,
                        default="1e-5,1e-4,1e-3,1e-2,1e-1",
                        help="Comma-separated lambda values for variance penalty grid")
    parser.add_argument("--kl_penalty", action="store_true",
                        help="Enable KL penalty flag for experiments")
    parser.add_argument("--variance_penalty", action="store_true",
                        help="Enable variance penalty flag for experiments")
    parser.add_argument("--n_0", type=int, default=100, help="Initial number of samples")
    parser.add_argument("--M", type=int, default=10, help="Number of splits")
    parser.add_argument("--split", default="doubling",
                        choices=["doubling","uniform","gaussian","linear_split"],
                        help="Split type for experiments")
    parser.add_argument("--epsilon", type=float, default=0, help="Epsilon value for experiments")
    parser.add_argument("--clipping_parameter", type=float, default=1e-3,
                        help="Clipping parameter for experiments")
    parser.add_argument("--contextual_modelling", default="linear",
                        choices=["linear","polynomial"], help="Contextual modelling type")
    parser.add_argument("--data", default="geometrical",
                        choices=["geometrical","other"], help="Data type")
    parser.add_argument("--validation", action="store_true", help="Enable validation flag")
    parser.add_argument("--pdf_type", default=None, help="PDF output type")
    parser.add_argument("--display", action="store_true", help="Show plots interactively")
    # Add explicit kl_reg and lambda_ args to avoid missing attributes in experiment
    parser.add_argument("--kl_reg", type=float, default=0.0, help="KL regularization value for experiments")
    parser.add_argument("--lambda_", type=float, default=0.0, help="Variance penalty lambda for experiments")
    args = parser.parse_args()

    # Parse grid values and parameter name
    if args.grid_type == "kl":
        grid_vals = [float(x) for x in args.kl_reg_values.split(",")]
        param_name = "kl_reg"
    else:
        grid_vals = [float(x) for x in args.lambda_values.split(",")]
        param_name = "lambda_"

    # Determine estimators and datasets
    all_estimators = ["is","sis","mis","mixt","multi_mixt","r_mixt","sr_mixt"]
    estimators = args.estimators or all_estimators
    if args.datasets:
        datasets = args.datasets
    else:
        if args.policy_type == "continuous":
            datasets = ["pricing","advertising","toy_env"]
        elif args.policy_type == "discrete":
            datasets = ["yeast","tmc2007","scene","discrete_synthetic"]
        else:
            datasets = [
                "synthetic_50_5","synthetic_20_5","synthetic_50_3",
                "synthetic_20_3","iris","wine","breast_cancer"
            ]

    # Collect results
    results = []
    cmap = plt.get_cmap("tab10")
    markers = ["o","s","^","d","x","v","*"]

    for dataset in datasets:
        plt.figure(figsize=(18, 10), dpi=150)
        plt.title(f"Loss Curves ({args.grid_type}) for {dataset}")
        est_cmap = plt.get_cmap("tab10")
        mark_list = ["o", "s", "^", "d", "x", "v", "*"]
        ax = plt.gca()

        # Containers for legend handles
        estimator_handles = []
        marker_handles = []
        plotted_estimators = set()
        plotted_values = set()

        for i, estimator in enumerate(estimators):
            color = est_cmap(i)
            # Create a dummy line for estimator legend
            handle_est = plt.Line2D([], [], color=color, linewidth=2)
            estimator_handles.append((handle_est, estimator.upper()))

            for j, val in enumerate(grid_vals):
                mean_losses, std_losses, base_perf, base_std, sky_perf, sky_std = \
                    run_grid_experiment(estimator, dataset, args, param_name, val)

                rollouts = np.arange(1, len(mean_losses) + 1)
                marker = mark_list[j % len(mark_list)]
                # Plot line
                line, = ax.plot(
                    rollouts,
                    mean_losses,
                    label=f"{estimator.upper()} {param_name}={val}",
                    marker=marker,
                    linestyle='-',
                    color=color,
                    linewidth=2
                )
                ax.fill_between(
                    rollouts,
                    mean_losses - std_losses,
                    mean_losses + std_losses,
                    alpha=0.2,
                    color=color
                )

                # Collect unique marker handle for grid value legend
                if val not in plotted_values:
                    handle_val = plt.Line2D([], [], color='k', marker=marker, linestyle='None')
                    marker_handles.append((handle_val, str(val)))
                    plotted_values.add(val)

                # Append results
                for m, loss in zip(rollouts, mean_losses):
                    results.append({
                        'Dataset': dataset,
                        'Estimator': estimator,
                        param_name: val,
                        'Rollout': int(m),
                        'Loss': float(loss)
                    })

        # First legend: Estimators (color)
        est_lines, est_labels = zip(*estimator_handles)
        
        legend1 = ax.legend(est_lines, est_labels, title="Estimator", loc='upper left', bbox_to_anchor=(1, 0.88))
        ax.add_artist(legend1)

        # Second legend: Grid values (marker)
        val_lines, val_labels = zip(*marker_handles)
        ax.legend(val_lines, val_labels, title=param_name, loc='lower left', bbox_to_anchor=(1.02, 0))

        plt.xlabel("Rollout")
        plt.ylabel("Loss")
        plt.tight_layout()
        out_dir = os.path.join("figures", args.grid_type, dataset)
        ensure_dir(out_dir)
        plt.savefig(os.path.join(out_dir, f"{args.grid_type}_{dataset}.pdf"), bbox_inches='tight')
        if args.display:
            plt.show()
        plt.close()

    # Save to CSV
    out_dir = os.path.join("results", args.grid_type)
    ensure_dir(out_dir)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, f"loss_{args.grid_type}_{args.policy_type}.csv"), index=False)
    print(f"Saved CSV to {out_dir}")

if __name__ == "__main__":
    main()
