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
    Run the experiment for given estimator, dataset, and one grid value (lambda_).
    Returns (mean_losses, std_losses, baseline_perf, baseline_std, skyline_perf, skyline_std).
    """
    local_args = copy.deepcopy(args)
    setattr(local_args, param_name, param_value)
    local_args.env_name = dataset
    local_args.estimator = estimator
    # Set penalty flags for variance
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

    # Determine max rollout length
    max_len = max(lst.shape[0] for lst in online_lists) if online_lists else 0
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
    baseline_perf = np.nanmean(base_arr[:, -1]) if n_runs > 0 else np.nan
    baseline_std = np.nanstd(base_arr[:, -1]) if n_runs > 0 else np.nan
    skyline_perf = np.nanmean(sky_arr[:, -1]) if n_runs > 0 else np.nan
    skyline_std = np.nanstd(sky_arr[:, -1]) if n_runs > 0 else np.nan

    return mean_losses, std_losses, baseline_perf, baseline_std, skyline_perf, skyline_std


def main():
    parser = argparse.ArgumentParser(description="Grid search experiments over variance penalties (lambda)")
    parser.add_argument("--policy_type", default="discrete",
                        choices=["discrete", "continuous", "multiclass"],
                        help="Policy type determines default datasets")
    parser.add_argument("--estimator", default="mis",
                        choices=["is","sis","mis","mixt","multi_mixt","r_mixt","sr_mixt"],
                        help="Estimator to run")
    parser.add_argument("--datasets", nargs='+', default=None,
                    
                        
                        help="Datasets to run; default: based on policy_type")
    parser.add_argument("--lambda_values", type=str,
                        default="0,1e-5,1e-4,1e-3,1e-2,1e-1",
                        help="Comma-separated lambda values for variance penalty grid")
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
    # Add explicit lambda_ arg to avoid missing attributes in experiment
    parser.add_argument("--lambda_", type=float, default=0.0, help="Variance penalty lambda for experiments")
    # Add dummy args for compatibility with experiment function
    parser.add_argument("--kl_penalty", action="store_true", help="KL penalty flag (not used)")
    parser.add_argument("--kl_reg", type=float, default=0.0, help="KL regularization value (not used)")
    parser.add_argument(
        "--adaptive_clipping",
        action="store_true",
        help="Enable adaptive clipping based on total sample size.",
    )
    args = parser.parse_args()

    # Parse grid values and parameter name
    grid_vals = [float(x) for x in args.lambda_values.split(",")]
    param_name = "lambda_"

    # Determine datasets
    if args.datasets:
        datasets = args.datasets
    else:
        if args.policy_type == "continuous":
            datasets = ["pricing","advertising","toy_env"]
        elif args.policy_type == "discrete":
            datasets = ["yeast","tmc2007","scene","discrete_synthetic"]
        else: # multiclass
            datasets = [
                "synthetic_50_5","synthetic_20_5","synthetic_50_3",
                "synthetic_20_3","iris","wine","breast_cancer"
            ]

    # Collect results
    results = []
    final_losses_by_dataset = defaultdict(list)
    cmap = plt.get_cmap("viridis") # Use a color-rich map like viridis

    # Determine grid layout
    num_datasets = len(datasets)
    if num_datasets == 0:
        print("No datasets to process.")
        return

    if num_datasets > 9:
        print(f"Warning: More than 9 datasets provided. Only the first 9 will be plotted.")
        datasets = datasets[:9]
        num_datasets = 9

    if num_datasets <= 3:
        nrows, ncols = 1, num_datasets
    elif num_datasets == 4:
        nrows, ncols = 2, 2
    else: # 5 to 9
        nrows, ncols = int(np.ceil(num_datasets / 3)), 3

    # --- 1. Generate Smoothed Line Plot Grid ---
    fig_line, axes_line = plt.subplots(nrows, ncols, figsize=(24, 18), dpi=150, constrained_layout=True)
    fig_line.suptitle(f"Smoothed Loss Curves for {args.estimator.upper()}", fontsize=20)
    axes_line = np.atleast_1d(axes_line).flatten()

    for i, dataset in enumerate(datasets):
        ax = axes_line[i]
        ax.set_title(f"Dataset: {dataset}")

        # Filter out 0 for color mapping, but keep it for iteration
        other_grid_vals = [v for v in grid_vals if v != 0]
        num_other_vals = len(other_grid_vals)
        
        all_losses_for_ax = []

        for j, val in enumerate(grid_vals):
            mean_losses, std_losses, base_perf, base_std, sky_perf, sky_std = \
                run_grid_experiment(args.estimator, dataset, args, param_name, val)

            if mean_losses.size > 0:
                rollouts = np.arange(1, len(mean_losses) + 1)
                
                # Apply rolling average for smoothing
                rolling_window = 5
                smooth_losses = pd.Series(mean_losses).rolling(window=rolling_window, min_periods=1).mean()
                all_losses_for_ax.append(smooth_losses)
                # Also smooth std dev for error bars
                smooth_std = pd.Series(std_losses).rolling(window=rolling_window, min_periods=1).mean()

                if val == 0:
                    color = 'red'
                    linestyle = ':'
                    label = 'iswerm'
                else:
                    # Find index in the filtered list for consistent color
                    try:
                        color_idx = other_grid_vals.index(val)
                    except ValueError:
                        color_idx = j # Fallback
                    color = cmap(color_idx / (num_other_vals - 1 if num_other_vals > 1 else 1))
                    linestyle = '-'
                    label = f"{param_name}={val}"

                # Plot smoothed line
                ax.plot(
                    rollouts,
                    smooth_losses,
                    label=label,
                    linestyle=linestyle,
                    color=color,
                    linewidth=3
                )

                # Add variance bars every 3 rounds
                error_bar_step = 3
                ax.errorbar(
                    rollouts[::error_bar_step],
                    smooth_losses[::error_bar_step],
                    yerr=smooth_std[::error_bar_step],
                    fmt='none',
                    ecolor=color,
                    capsize=2,
                    alpha=0.6
                )

                # Store final loss for the bar plot
                final_losses_by_dataset[dataset].append({'lambda': val, 'loss': smooth_losses.iloc[-1], 'color': color})

                # Append original (non-smoothed) results
                for m, loss in zip(rollouts, mean_losses):
                    results.append({
                        'Dataset': dataset,
                        'Estimator': args.estimator,
                        param_name: val,
                        'Rollout': int(m),
                        'Loss': float(loss)
                    })
        
        # Set y-limits to zoom in on the data
        if all_losses_for_ax:
            min_loss = min(l.min() for l in all_losses_for_ax)
            max_loss = max(l.max() for l in all_losses_for_ax)
            y_margin = (max_loss - min_loss) * 0.1  # 10% margin
            ax.set_ylim(min_loss - y_margin, max_loss + y_margin)

        ax.set_xlabel("Rollout")
        ax.set_ylabel("Loss")
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Hide any unused subplots for the line graph
    for i in range(len(datasets), len(axes_line)):
        axes_line[i].set_visible(False)

    # Create a single shared legend for the line plot figure
    if len(datasets) > 0:
        handles, labels = axes_line[0].get_legend_handles_labels()
        fig_line.legend(handles, labels, title=param_name, loc='center right', bbox_to_anchor=(1.15, 0.5))

    # Save the line plot figure
    dataset_names = "_".join(datasets)
    out_dir_lines = os.path.join("figures", "lambda_search")
    ensure_dir(out_dir_lines)
    line_plot_path = os.path.join(out_dir_lines, f"line_plot_{args.estimator}_{dataset_names}.pdf")
    plt.savefig(line_plot_path, bbox_inches='tight')
    if args.display:
        plt.show()
    plt.close(fig_line)
    print(f"Saved line plot to {line_plot_path}")


    # --- 2. Generate Final Loss Bar Plot Grid ---
    fig_bar, axes_bar = plt.subplots(nrows, ncols, figsize=(24, 18), dpi=150, constrained_layout=True)
    fig_bar.suptitle(f"Final Loss Comparison for {args.estimator.upper()}", fontsize=20)
    axes_bar = np.atleast_1d(axes_bar).flatten()

    for i, dataset in enumerate(datasets):
        ax = axes_bar[i]
        ax.set_title(f"Dataset: {dataset}")
        
        final_losses = final_losses_by_dataset[dataset]
        if not final_losses:
            continue

        labels = [str(item['lambda']) for item in final_losses]
        losses = [item['loss'] for item in final_losses]
        colors = [item['color'] for item in final_losses]

        ax.bar(labels, losses, color=colors)
        
        ax.set_xlabel(f"{param_name} value")
        ax.set_ylabel("Final Smoothed Loss")
        ax.grid(True, axis='y', linestyle='--', linewidth=0.5)
        # Rotate labels for better readability if they are long
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Hide any unused subplots for the bar graph
    for i in range(len(datasets), len(axes_bar)):
        axes_bar[i].set_visible(False)

    # Save the bar plot figure
    out_dir_bars = os.path.join("figures", "lambda_search")
    ensure_dir(out_dir_bars)
    bar_plot_path = os.path.join(out_dir_bars, f"bar_plot_{args.estimator}_{dataset_names}.pdf")
    plt.savefig(bar_plot_path, bbox_inches='tight')
    if args.display:
        plt.show()
    plt.close(fig_bar)
    print(f"Saved bar plot to {bar_plot_path}")


    # Save to CSV
    out_dir = os.path.join("results", "lambda_search")
    ensure_dir(out_dir)
    df = pd.DataFrame(results)
    if not df.empty:
        csv_path = os.path.join(out_dir, f"loss_lambda_{args.estimator}_{args.policy_type}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV to {csv_path}")

if __name__ == "__main__":
    main()

