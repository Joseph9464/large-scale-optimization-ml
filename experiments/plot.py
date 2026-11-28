"""Render figures from the archived CSV files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    root = parser.parse_args().output
    target = root / "figures"
    target.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def line_plot(name, frame, group, x, y, *, xlabel, ylabel, logx=False, logy=False):
        fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
        for label, data in frame.groupby(group):
            averages = data.groupby(x)[y].median()
            ax.plot(averages.index, averages, label=str(label))
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            xscale="log" if logx else "linear",
            yscale="log" if logy else "linear",
        )
        ax.legend()
        for ext in ("png", "pdf"):
            fig.savefig(target / f"{name}.{ext}", dpi=300)
        plt.close(fig)

    curves = pd.read_csv(root / "conditioning_history.csv")
    curves = curves[(curves.condition == 1000) & (curves.seed == 42)].copy()
    curves["gap"] = curves.gap.clip(lower=1e-14)
    for x, label in (
        ("iteration", "Iteration"),
        ("elapsed_seconds", "Wall time (s)"),
        ("gradient_evaluations", "Full-gradient evaluations"),
    ):
        line_plot(
            f"convergence_{x}",
            curves,
            "method",
            x,
            "gap",
            xlabel=label,
            ylabel="Objective gap (floor 1e-14)",
            logy=True,
        )
    final = pd.read_csv(root / "conditioning.csv")
    line_plot(
        "conditioning",
        final,
        "method",
        "condition",
        "gap",
        xlabel="Condition number",
        ylabel="Final exact expression for objective gap",
        logx=True,
        logy=True,
    )
    reference = curves[curves.method == "triple_momentum"].copy()
    rho = 1 - 1 / np.sqrt(1000)
    bound = reference.gap.iloc[0] * np.exp(2 * np.log(rho) * reference.iteration)
    reference["method"] = "Triple Momentum empirical"
    guide = reference.assign(
        method="rho squared rate guide", gap=np.maximum(bound, 1e-14)
    )
    line_plot(
        "rate_guide",
        pd.concat([reference, guide]),
        "method",
        "iteration",
        "gap",
        xlabel="Iteration",
        ylabel="Objective gap / anchored rate guide",
        logy=True,
    )

    scale = pd.read_csv(root / "scalability.csv")
    line_plot(
        "scalability",
        scale,
        "method",
        "dimension",
        "seconds",
        xlabel="Variables",
        ylabel="Wall time (s)",
        logx=True,
        logy=True,
    )
    scale["peak_mib"] = scale.traced_peak_bytes / 2**20
    line_plot(
        "memory",
        scale,
        "method",
        "dimension",
        "peak_mib",
        xlabel="Variables",
        ylabel="Peak traced allocations (MiB)",
        logx=True,
        logy=True,
    )
    sparse = pd.read_csv(root / "sparsity.csv")
    line_plot(
        "sparsity",
        sparse,
        "method",
        "penalty",
        "nonzeros",
        xlabel="L1 penalty",
        ylabel="Nonzero coefficients",
    )
    logistic = pd.read_csv(root / "stochastic.csv")
    stochastic_trace = pd.read_csv(root / "stochastic_history.csv")
    stochastic_trace = stochastic_trace.query(
        "batch == 16 and rate == 0.02 and seed == 42"
    )
    line_plot(
        "stochastic_passes",
        stochastic_trace,
        "method",
        "passes",
        "objective",
        xlabel="Equivalent training passes (sample gradients)",
        ylabel="Training objective",
    )
    lasso_trace = pd.read_csv(root / "sparsity_history.csv")
    lasso_trace = lasso_trace.query("penalty == 0.05 and seed == 42").copy()
    lasso_trace["gap"] = lasso_trace.gap.clip(lower=1e-14)
    line_plot(
        "lasso_convergence",
        lasso_trace,
        "method",
        "iteration",
        "gap",
        xlabel="Method iterations",
        ylabel="Gap to numerical reference (floor 1e-14)",
        logy=True,
    )
    details = logistic[logistic.batch == 16]
    line_plot(
        "predictive",
        details,
        "method",
        "rate",
        "f1",
        xlabel="Learning rate (batch 16)",
        ylabel="Held-out F1",
    )
    line_plot(
        "batch_sensitivity",
        logistic[logistic.rate == 0.02],
        "method",
        "batch",
        "objective",
        xlabel="Mini-batch size",
        ylabel="Training objective",
        logx=True,
    )


if __name__ == "__main__":
    main()
