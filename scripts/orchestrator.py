"""Run the C worker in parallel over chunks of discriminants.

Each chunk [cs, ce] gets its own dataset file, chunks/XX/YY/cs-ce.bin, see
chunk_path(): together, these files form the dataset.
"""

import os
import subprocess
import time
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from itertools import chain, pairwise
from pathlib import Path

import click
from joblib import Parallel, delayed

CHUNK_SIZE = 10**13


def parse_d(_ctx: click.Context, _param: click.Parameter, value: str) -> int:
    """Parse a discriminant magnitude such as 3, 100000000000 or 1e11.

    Used as a click callback, so that errors name the option.

    Goes through Decimal rather than float, which is exact only up to 2^53.
    """
    try:
        d = Decimal(value)
    except InvalidOperation:
        d = None
    if d is None or not d.is_finite() or d != d.to_integral_value() or d < 0:
        msg = f"{value!r} is not a nonnegative integer"
        raise click.BadParameter(msg)
    return int(d)


def chunk_path(chunks_dir: Path, d_start: int, d_end: int) -> Path:
    """Return the dataset file of the chunk [d_start, d_end].

    With k = d_start // CHUNK_SIZE, the file goes to chunks_dir/XX/YY, where
    XX and YY are the two-digit groups of k above its last two digits: for
    CHUNK_SIZE = 10^13, the digits of 10^17 .. 10^18 and 10^15 .. 10^16 of
    d_start. Up to 10^19, this makes at most 100 entries per directory.
    """
    k = d_start // CHUNK_SIZE
    subdir = Path(f"{k // 10**4 % 100:02d}", f"{k // 100 % 100:02d}")
    return chunks_dir / subdir / f"{d_start}-{d_end}.bin"


def job(
    binary_path: str, d_start: int, d_end: int, output: Path
) -> tuple[int, int, list[int]]:
    """Invoke the worker binary on the chunk [d_start, d_end].

    The binary writes the dataset of the chunk as it goes, to a temporary
    file that only replaces output once the binary succeeded, so an existing
    output is never partial. It also prints one FS discriminant per line,
    which are reported as they come.

    Returns (d_start, d_end, fs_discriminants).
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    cmd = [binary_path, str(d_start), str(d_end), str(tmp_output)]
    fs_discriminants = []
    with subprocess.Popen(  # noqa: S603
        cmd, stdout=subprocess.PIPE, text=True
    ) as worker:
        assert worker.stdout is not None  # noqa: S101 (stdout=PIPE)
        for line in worker.stdout:
            d = int(line)
            fs_discriminants.append(d)
            click.echo(f"FS discriminant found: {d}")
    if worker.returncode != 0:
        click.echo(
            f"[ERROR] Worker failed on range [{d_start}, {d_end}]",
            err=True,
        )
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    tmp_output.replace(output)
    return (d_start, d_end, fs_discriminants)


def chunk_intervals(start: int, end: int) -> Iterator[tuple[int, int]]:
    """Yield the inclusive chunks [cs, ce] of CHUNK_SIZE covering [start, end).

    The last chunk is shorter if end - start is not a multiple of CHUNK_SIZE.
    """
    boundaries = chain(range(start, end, CHUNK_SIZE), [end])
    for cs, next_cs in pairwise(boundaries):
        yield (cs, next_cs - 1)


def n_done_from_intervals(
    intervals: list[tuple[int, int]], d_min: int, d_max: int
) -> int:
    """Return how many d in [d_min, d_max) the disjoint intervals cover."""
    return sum(max(0, min(hi, d_max) - max(lo, d_min)) for lo, hi in intervals)


def todo_chunk_intervals(
    start: int, end: int, done_intervals: list[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """Yield the chunks of [start, end) not fully covered by done_intervals."""
    for cs, ce in chunk_intervals(start, end):
        if n_done_from_intervals(done_intervals, cs, ce + 1) < ce + 1 - cs:
            yield (cs, ce)


def update_intervals(
    intervals: list[tuple[int, int]], d_min: int, d_max: int
) -> list[tuple[int, int]]:
    """Add the half-open interval [d_min, d_max) to a list of disjoint ones.

    Overlapping or adjacent intervals (e.g. [1, 6) and [6, 9)) are merged.

    Returns the sorted, merged list of intervals.
    """
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted([*intervals, (d_min, d_max)]):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def load_intervals(path: Path) -> list[tuple[int, int]]:
    """Read [d_min, d_max) intervals from path, one "d_min d_max" per line."""
    if not path.exists():
        return []
    intervals = []
    with path.open() as f:
        for line in f:
            if line.strip():
                d_min, d_max = line.split()
                intervals.append((int(d_min), int(d_max)))
    return intervals


def save_intervals(path: Path, intervals: list[tuple[int, int]]) -> None:
    """Write [d_min, d_max) intervals to path, one "d_min d_max" per line.

    Writes to a temporary file first so that a crash never leaves path
    half-written.
    """
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text("".join(f"{lo} {hi}\n" for lo, hi in intervals))
    tmp_path.replace(path)


def save_fsds(path: Path, fsds: list[int]) -> None:
    """Append FS discriminants to path, one per line."""
    with path.open("a") as f:
        f.writelines(f"{d}\n" for d in fsds)


@click.command()
@click.option(
    "--start",
    default="3",
    callback=parse_d,
    help="Start discriminant D (default: 3)",
)
@click.option(
    "--end",
    default="1e11",
    callback=parse_d,
    help="End discriminant D (default: 10^11), not inclusive",
)
@click.option(
    "--n-workers",
    type=int,
    default=-1,
    help="Parallel workers (-1 for all CPU cores)",
)
@click.option(
    "--binary",
    type=click.Path(exists=True),  # don't need it as a pathlib.Path
    default="./worker",
    help="Path to compiled C worker binary",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default="./results",
    help="Directory for state and output files",
)
def main(
    start: int,
    end: int,
    n_workers: int,
    binary: str,
    output_dir: Path,
) -> None:
    """Build the witness dataset of the discriminants in [start, end)."""
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    done_file = output_dir / "done.txt"
    fsd_file = output_dir / "fsd.txt"

    done_intervals = load_intervals(done_file)

    n_workers = (os.cpu_count() or 1) if n_workers == -1 else n_workers

    click.echo("==================================================")
    click.echo(f" Search Range : [{start:,}, {end:,}]")
    click.echo(f" Chunk Size   : {CHUNK_SIZE:,}")
    click.echo(f" Worker Cores : {n_workers}")
    click.echo("==================================================\n")

    # The progress is over the whole range [start, end), counting the parts
    # done by previous runs, while the speed and the ETA only count this run
    n_total = end - start
    n_done_before = n_done_from_intervals(done_intervals, start, end)
    n_done = 0
    n_todo = n_total - n_done_before
    n_fsds = 0

    jobs = (
        delayed(job)(binary, cs, ce, chunk_path(chunks_dir, cs, ce))
        for cs, ce in todo_chunk_intervals(start, end, done_intervals)
    )
    executor = Parallel(n_jobs=n_workers, return_as="generator")
    start_time = time.perf_counter()
    results = executor(jobs)

    for cs, ce, fsds in results:
        n_fsds += len(fsds)
        save_fsds(fsd_file, fsds)

        # Chunks are inclusive [cs, ce], done intervals are [d_min, d_max)
        n_done += (ce + 1 - cs) - n_done_from_intervals(
            done_intervals, cs, ce + 1
        )
        done_intervals = update_intervals(done_intervals, cs, ce + 1)
        save_intervals(done_file, done_intervals)

        elapsed = time.perf_counter() - start_time
        speed = n_done / elapsed
        eta_sec = (n_todo - n_done) / speed
        n_done_total = n_done_before + n_done
        click.echo(
            f"\r[{(n_done_total / n_total) * 100:5.1f}%] "
            f"{n_done_total / 1e9:.1f}B/{n_total / 1e9:.1f}B | "
            f"Speed: {speed / 1e9:6.2f} Bd/s | "
            f"ETA: {eta_sec / (3600 * 24):5.2f}d | "
            f"New FSDs: {n_fsds}",
            nl=False,
        )

    elapsed = time.perf_counter() - start_time
    click.echo(f"\n\nDone in {elapsed / 3600:.2f} hours.")
    click.echo(f"Dataset chunks saved to: {chunks_dir.resolve()}")
    click.echo(f"FS discriminants saved to: {fsd_file.resolve()}")


if __name__ == "__main__":
    main()
