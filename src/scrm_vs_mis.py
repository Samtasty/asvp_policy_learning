import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Add base directory to system path
base_dir = os.path.join(os.getcwd(), "../..")
sys.path.append(base_dir)



from experiments import experiment

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)

def run_one(estimator: str, base_args: argparse.Namespace, seeds: list[int]):
    """Run multiple experiments for one estimator across seeds and return mean/std/matrix."""
    series = []
    for seed in seeds:
        local = argparse.Namespace(**vars(base_args))
        local.estimator = estimator
        local.policy_type = "continuous"
        local.contextual_modelling = "linear"
        local.data = "geometrical"
        local.validation = False
        local.pdf_type = 'normal'
        local.epsilon = 0.0
        local.clipping_parameter = 1e-4
        local.lambda_ = 0.0
        local.variance_penalty = False
        local.split = "linear_split"  # ensure valid split
        local.kl_penalty = False
        local.kl_reg = 0.0
        local.display = False
        local.seed = seed
        # Ensure 1000 samples per round (pass both common names for compatibility)
        local.n_per_round = getattr(base_args, "n_per_round", 1000)
        local.n = getattr(base_args, "n_per_round", 1000)

        hist = experiment(args=local)
        series.append(np.asarray(hist.online_loss, dtype=float))

    # pad to max length
    max_len = max(len(s) for s in series)
    mat = np.full((len(series), max_len), np.nan)
    for i, s in enumerate(series):
        mat[i, : len(s)] = s
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0)
    return {"mean": mean, "std": std, "matrix": mat}

def make_latex_table(losses_at_10_all: dict, envs: list[str]) -> str:
    # losses_at_10_all: {estimator: {env: (mean, std)}}
    cols = "l" + "c" * len(envs)
    lines = [
        f"\\begin{{tabular}}{{{cols}}}",
        r"\hline",
        "Estimator & " + " & ".join(envs) + r" \\",
        r"\hline",
    ]
    for est in ["is", "mis", "sis"]:
        row = [est.upper()]
        for env in envs:
            mu, sd = losses_at_10_all.get(est, {}).get(env, (np.nan, np.nan))
            if np.isnan(mu) or np.isnan(sd):
                row.append("--")
            else:
                row.append(f"{mu:.4f} $\\pm$ {sd:.4f}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Compare IS, MIS, SIS on a continuous environment.")
    parser.add_argument("--env_name", default="pricing", choices=["pricing", "advertising", "toy_env"], help="Continuous environment name")
    parser.add_argument("--n_0", type=int, default=100, help="Initial number of samples")
    # Each round should use 1000 samples
    parser.add_argument("--n_per_round", type=int, default=1000, help="Number of samples collected per round")
    parser.add_argument("--M", type=int, default=10, help="Number of rounds (use 10 for the requested table)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds; overrides --seed if set")
    parser.add_argument("--display", action="store_true", help="Show the figure interactively")
    # New: allow multiple environments; default to all
    parser.add_argument("--envs", type=str, default=None, help="Comma-separated environments for the LaTeX table (default: all)")
    # New: explicit latex output path
    parser.add_argument("--latex_path", type=str, default=None, help="Output .tex filepath for the combined LaTeX table")
    args = parser.parse_args()

    # Build seed list: default to 10 seeds starting from --seed
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [args.seed + i for i in range(10)]

    # Resolve environments for the table (and figures)
    envs = [e.strip() for e in args.envs.split(",")] if args.envs else ["pricing", "advertising", "toy_env"]

    estimators = ["is", "mis", "sis"]

    # Collect stats and figures per environment
    losses_at_10_all = {est: {} for est in estimators}
    for env in envs:
        env_args = argparse.Namespace(**vars(args))
        env_args.env_name = env

        stats = {}
        for est in estimators:
            stats[est] = run_one(est, env_args, seeds)

        # Plot side-by-side subplots (mean ± std) for this environment
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=150, sharey=True)
        for ax, est in zip(axes, estimators):
            y = np.atleast_1d(stats[est]["mean"])
            e = np.atleast_1d(stats[est]["std"])
            x = np.arange(1, len(y) + 1)
            ax.plot(x, y, marker="o", linewidth=2, label=f"{est.upper()} (mean)")
            ax.fill_between(x, y - e, y + e, alpha=0.2)
            ax.set_title(f"{est.upper()}")
            ax.set_xlabel("Round")
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("Online loss")
        plt.suptitle(f"IS vs MIS vs SIS on {env} (continuous) | seeds={seeds}")
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        out_fig_dir = os.path.join("figures", "compare_continuous", env)
        ensure_dir(out_fig_dir)
        fig_path = os.path.join(out_fig_dir, f"compare_{env}.pdf")
        plt.savefig(fig_path, bbox_inches="tight")
        if args.display:
            plt.show()
        plt.close(fig)

        # Compute mean ± std at round 10 across seeds for this environment
        for est in estimators:
            mat = stats[est]["matrix"]
            vals = mat[:, 9] if mat.shape[1] >= 10 else np.full((mat.shape[0],), np.nan)
            mu = float(np.nanmean(vals)) if np.isfinite(np.nanmean(vals)) else np.nan
            sd = float(np.nanstd(vals)) if np.isfinite(np.nanstd(vals)) else np.nan
            losses_at_10_all[est][env] = (mu, sd)

    # LaTeX table over all environments with mean ± std
    latex = make_latex_table(losses_at_10_all, envs)
    print("\nLaTeX table (mean ± std online loss after 10 rounds across seeds):\n")
    print(latex)

    # Write LaTeX table to a file
    if args.latex_path:
        ensure_dir(os.path.dirname(args.latex_path))
        out_tex_path = args.latex_path
    else:
        out_tex_dir = os.path.join("results", "compare_continuous")
        ensure_dir(out_tex_dir)
        out_tex_path = os.path.join(out_tex_dir, "online_loss_10_all_envs.tex")

    with open(out_tex_path, "w") as f:
        f.write(latex + "\n")
    print(f"\nSaved LaTeX table to: {out_tex_path}")

if __name__ == "__main__":
    main()

