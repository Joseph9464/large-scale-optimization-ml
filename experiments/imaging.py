"""Run a reproducible masked and noisy image reconstruction experiment."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from optimization.algorithms.proximal import solve_proximal
from optimization.operators.proximal import soft_threshold
from optimization.problems.imaging import Imaging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    truth = (
        0.15
        + 0.6 * (x**2 + y**2 < 0.62**2)
        + 0.2 * ((x + 0.25) ** 2 + (y - 0.15) ** 2 < 0.2**2)
    )
    rows = []
    for seed in (7, 42, 91):
        rng = np.random.default_rng(seed)
        mask = rng.random(truth.shape) > 0.25
        observed = np.where(mask, truth + rng.normal(0, 0.12, truth.shape), 0)
        methods = {"zero_filled": np.clip(observed, 0, 1)}
        for name in ("ista", "fista"):
            image = Imaging(observed, mask, 0.085)
            outcome = solve_proximal(
                image.value,
                image.gradient,
                lambda point, step, weight=image.l1: soft_threshold(
                    point, weight * step
                ),
                np.zeros(truth.size),
                lipschitz=1,
                accelerated=name == "fista",
                max_iterations=100,
            )
            methods[name] = np.clip(image.image(outcome.solution), 0, 1)
        for name, reconstructed in methods.items():
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "psnr_db": peak_signal_noise_ratio(
                        truth, reconstructed, data_range=1
                    ),
                    "ssim": structural_similarity(truth, reconstructed, data_range=1),
                    "observed_fraction": float(mask.mean()),
                }
            )
        if seed == 42:
            fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
            for ax, (label, image) in zip(
                axes, [("Ground truth", truth), *methods.items()], strict=True
            ):
                ax.imshow(image, cmap="gray", vmin=0, vmax=1)
                ax.set_title(label.replace("_", " ").title())
                ax.set_axis_off()
            for ext in ("png", "pdf"):
                fig.savefig(figures / f"imaging.{ext}", dpi=300)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(args.output / "imaging.csv", index=False)
    print(pd.DataFrame(rows).groupby("method")[["psnr_db", "ssim"]].mean().round(3))


if __name__ == "__main__":
    main()
