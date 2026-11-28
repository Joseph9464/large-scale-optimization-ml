"""Run and archive the optimization benchmarks."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from optimization import benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        choices=["all", "conditioning", "sparsity", "stochastic", "scalability"],
        default="all",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("conditioning", "sparsity", "stochastic", "scalability"):
        if args.study not in ("all", name):
            continue
        outcome = getattr(benchmark, name)()
        rows, *history = outcome if isinstance(outcome, tuple) else (outcome,)
        pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)
        if history:
            pd.DataFrame(history[0]).to_csv(
                args.output / f"{name}_history.csv", index=False
            )
        print(name, len(rows), "runs")

    import os

    model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        model = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            model,
        )
    (args.output / "environment.json").write_text(
        json.dumps(
            {
                "platform": platform.platform(),
                "cpu_model": model,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
