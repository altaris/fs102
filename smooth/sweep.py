"""Gather the minimal offsets $L$ of the worker for all $K$ in a range."""

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict

import click
import matplotlib.pyplot as plt
import pandas as pd

BOUND_LINE = re.compile(
    r"k=(\d+) p_k=(\d+) -> (?:l=(\d+) d_min=(\d+)|didn't find offset)"
)
"""The line logged by the worker with the result for $K$"""


class Result(TypedDict):
    """The result for $K$, $L$ and $d_{min}$ are `None` if $L$ wasn't found."""

    k: int
    p_k: int
    l: int | None  # noqa: E741
    d_min: int | None


COLUMNS = list(Result.__annotations__)

DTYPES = {"k": "Int64", "p_k": "Int64", "l": "Int64", "d_min": object}
"""The dtypes of the results, with d_min as Python ints since it may not fit
in 64 bits"""


def find_offset(worker: Path, n_primes: int, k: int) -> Result | None:
    """Return $K$, $p_K$, the minimal $L$ and $d_{min} = 4 p_{K+L}^2$.

    Return `None` if the worker failed, or didn't log a result.
    """
    result = subprocess.run(  # noqa: S603
        [worker, str(n_primes), str(k), str(k)],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"OMP_NUM_THREADS": "1"},
    )
    if result.returncode != 0:
        click.echo(
            f"K = {k}: worker failed with exit code {result.returncode}:\n"
            f"{result.stderr}",
            err=True,
        )
        return None
    match = BOUND_LINE.search(result.stdout)
    if match is None:
        click.echo(
            f"K = {k}: no result in the worker's output:\n{result.stdout}",
            err=True,
        )
        return None
    k_str, p_k, l, d_min = match.groups()  # noqa: E741
    return {
        "k": int(k_str),
        "p_k": int(p_k),
        "l": None if l is None else int(l),
        "d_min": None if d_min is None else int(d_min),
    }


def to_dataframe(rows: list[Result]) -> pd.DataFrame:
    """Return the results as a dataframe, with one row per result."""
    return pd.DataFrame(rows, columns=COLUMNS, dtype=object).astype(DTYPES)


def read_results(path: Path) -> pd.DataFrame:
    """Return the results saved in a CSV file, or none if it doesn't exist."""
    if not path.exists():
        return to_dataframe([])
    df = pd.read_csv(
        path, converters={"d_min": lambda x: int(x) if x else None}
    )
    return df.astype(DTYPES)


def save_results(path: Path, df: pd.DataFrame) -> None:
    """Save the results through a temporary file, so it is never cut short."""
    tmp = path.with_suffix(".tmp")
    df.sort_values("k").to_csv(tmp, index=False)
    tmp.replace(path)


def plot_hist(path: Path, offsets: pd.Series, k_min: int, k_max: int) -> None:
    """Plot the histogram of the offsets $L - K$, one bin per value."""
    bins = [x - 0.5 for x in range(offsets.min(), offsets.max() + 2)]
    fig, ax = plt.subplots()
    offsets.plot.hist(ax=ax, bins=bins, legend=False)
    ax.set_xlabel("$L - K$")
    ax.set_ylabel("number of $K$")
    ax.set_title(f"Minimal offsets for $K$ in [{k_min}, {k_max}]")
    stats = (
        f"min {offsets.min()}\nmax {offsets.max()}\nmean {offsets.mean():.2f}"
    )
    ax.text(
        0.97,
        0.97,
        stats,
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "alpha": 0.8},
    )
    fig.savefig(path)
    plt.close(fig)


def plot_line(path: Path, kl: pd.DataFrame, k_min: int, k_max: int) -> None:
    """Plot the minimal $L$ against $K$, with the line $L = K$ dashed."""
    fig, ax = plt.subplots()
    kl.plot(ax=ax, x="k", y="l", label="minimal $L$")
    ax.axline((0, 0), slope=1, color="gray", linestyle="--", label="$L = K$")
    ax.set_xlabel("$K$")
    ax.set_ylabel("$L$")
    ax.set_title(f"Minimal offsets for $K$ in [{k_min}, {k_max}]")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


@click.command()
@click.argument("k_min", type=click.IntRange(min=1))
@click.argument("k_max", type=click.IntRange(min=1))
@click.option(
    "--worker",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default="out/worker",
    show_default=True,
    help="Path to the worker binary.",
)
@click.option(
    "--n-primes",
    type=click.IntRange(min=2),
    help="Bound on K + L, by default 4 K_MAX.",
)
@click.option(
    "--jobs",
    type=click.IntRange(min=1),
    default=os.cpu_count(),
    show_default=True,
    help="Number of workers run in parallel.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    help=(
        "CSV file, by default results/offsets_K_MIN_K_MAX.csv, updated as the "
        "results come, whose K are not rerun. The plots are saved "
        "next to it, as *_k.png and *_l.png."
    ),
)
def main(
    k_min: int,
    k_max: int,
    worker: Path,
    n_primes: int | None,
    jobs: int,
    output: Path | None,
) -> None:
    """Find the minimal offset L for each K in [K_MIN, K_MAX]."""
    if n_primes is None:
        n_primes = 4 * k_max
    if not k_min <= k_max < n_primes:
        msg = "need K_MIN <= K_MAX < N_PRIMES"
        raise click.UsageError(msg)
    if output is None:
        output = Path("results") / f"offsets_{n_primes}_{k_min}_{k_max}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    df = read_results(output)

    with ThreadPoolExecutor(jobs) as executor:
        futures = [
            executor.submit(find_offset, worker, n_primes, k)
            for k in range(k_min, k_max + 1)
            if k not in set(df["k"])
        ]
        with click.progressbar(
            as_completed(futures), length=len(futures)
        ) as progress:
            for future in progress:
                row = future.result()
                if row is None:
                    continue
                df = pd.concat([df, to_dataframe([row])])
                save_results(output, df)
    df = df.sort_values("k")
    click.echo(f"wrote {output}")

    kl = df[["k", "l"]].dropna()
    if (n_missing := len(df) - len(kl)) > 0:
        click.echo(f"no L found for {n_missing} K's, try a larger --n-primes")
    if not kl.empty:
        p = output.with_name(f"{output.stem}_k.png")
        plot_hist(p, kl["l"] - kl["k"], k_min, k_max)
        click.echo(f"wrote {p}")
        p = output.with_name(f"{output.stem}_l.png")
        plot_line(p, kl, k_min, k_max)
        click.echo(f"wrote {p}")


if __name__ == "__main__":
    main()
