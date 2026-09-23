"""Run the C worker in parallel over chunks of discriminants."""

import os
import subprocess
import time
from collections.abc import Iterator
from itertools import chain, pairwise
from pathlib import Path

import click
from joblib import Parallel, delayed

CHUNK_SIZE = 10**9  # Discriminants per chunk


def job(
    binary_path: str, d_start: int, d_end: int, output_file: Path
) -> tuple[int, int, list[int]]:
    """Invoke the worker binary on the chunk [d_start, d_end].

    The binary's stdout is streamed line by line to a temporary file, and FS
    discriminants (lines with no witness form) are reported as they come.
    The temporary file is renamed to output_file only once the binary
    succeeds, so an existing output_file means the chunk is complete. If the
    binary wrote nothing, the temporary file is removed instead, to not
    clutter the output directory (the done intervals still record the chunk).

    Returns (d_start, d_end, survivors).
    """
    cmd = [binary_path, str(d_start), str(d_end)]
    fs_discriminants = []
    tmp_file = output_file.with_suffix(".tmp")
    with (
        tmp_file.open("w") as out_f,
        subprocess.Popen(  # noqa: S603
            cmd, stdout=subprocess.PIPE, text=True
        ) as worker,
    ):
        assert worker.stdout is not None  # noqa: S101 (stdout=PIPE)
        for line in worker.stdout:
            out_f.write(line)
            fields = line.split()
            if len(fields) == 1:
                d = int(fields[0])
                fs_discriminants.append(d)
                click.echo(f"FS discriminant found: {d}")
    if worker.returncode != 0:
        click.echo(
            f"\n[ERROR] Worker failed on range [{d_start}, {d_end}]",
            err=True,
        )
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    if tmp_file.stat().st_size == 0:
        tmp_file.unlink()
    else:
        tmp_file.replace(output_file)
    return (d_start, d_end, fs_discriminants)


def chunk_intervals(start: int, end: int) -> Iterator[tuple[int, int]]:
    """Yield the inclusive chunks [cs, ce] of CHUNK_SIZE covering [start, end).

    The last chunk is shorter if end - start is not a multiple of CHUNK_SIZE.
    """
    boundaries = chain(range(start, end, CHUNK_SIZE), [end])
    for cs, next_cs in pairwise(boundaries):
        yield (cs, next_cs - 1)


def covered_length(
    intervals: list[tuple[int, int]], d_min: int, d_max: int
) -> int:
    """Return how many d in [d_min, d_max) the disjoint intervals cover."""
    return sum(max(0, min(hi, d_max) - max(lo, d_min)) for lo, hi in intervals)


def todo_chunk_intervals(
    start: int,
    end: int,
    chunks_dir: Path,
    done_intervals: list[tuple[int, int]],
) -> Iterator[tuple[int, int]]:
    """Yield the chunks of [start, end) that still need to be run.

    A chunk is skipped if it has an output file or is fully covered by the
    done intervals.
    """
    for cs, ce in chunk_intervals(start, end):
        has_output = (chunks_dir / f"{cs}_{ce}.txt").exists()
        is_done = covered_length(done_intervals, cs, ce + 1) == ce + 1 - cs
        if not (has_output or is_done):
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


@click.command()
@click.option(
    "--start", type=float, default=3, help="Start discriminant D (default: 3)"
)
@click.option(
    "--end",
    type=float,
    default=10**11,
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
    start: float,
    end: float,
    n_workers: int,
    binary: str,
    output_dir: Path,
) -> None:
    """Search for fully symmetric discriminants in [start, end)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    done_file = output_dir / "done.txt"
    results_file = output_dir / "result.txt"
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    done_intervals = load_intervals(done_file)

    n_workers = (os.cpu_count() or 1) if n_workers == -1 else n_workers
    start, end = int(start), int(end)

    click.echo("==================================================")
    click.echo(f" Search Range : [{start:,}, {end:,}]")
    click.echo(f" Chunk Size   : {CHUNK_SIZE:,}")
    click.echo(f" Worker Cores : {n_workers}")
    click.echo("==================================================\n")

    n_done = 0
    n_todo = (end - start) - covered_length(done_intervals, start, end)
    all_fsd = []  # at most 102 elements ;)

    jobs = (
        delayed(job)(binary, cs, ce, chunks_dir / f"{cs}_{ce}.txt")
        for cs, ce in todo_chunk_intervals(
            start, end, chunks_dir, done_intervals
        )
    )
    executor = Parallel(n_jobs=n_workers, return_as="generator")
    start_time = time.perf_counter()
    results = executor(jobs)

    with results_file.open("a") as fp:
        for cs, ce, fsd in results:
            for d in fsd:
                all_fsd.append(d)
                fp.write(f"{d}\n")
            fp.flush()

            # Chunks are inclusive [cs, ce], done intervals are [d_min, d_max)
            n_done += (ce + 1 - cs) - covered_length(
                done_intervals, cs, ce + 1
            )
            done_intervals = update_intervals(done_intervals, cs, ce + 1)
            save_intervals(done_file, done_intervals)

            elapsed = time.perf_counter() - start_time
            speed = n_done / elapsed
            eta_sec = (n_todo - n_done) / speed
            click.echo(
                f"\r[{(n_done / n_todo) * 100:5.1f}%] "
                f"{n_done / 1e9:.1f}B/{n_todo / 1e9:.1f}B | "
                f"Speed: {speed / 1e6:6.2f} M/s | "
                f"ETA: {eta_sec / 3600:5.2f}h | "
                f"New FSDs: {len(all_fsd)}",
                nl=False,
            )

    elapsed = time.perf_counter() - start_time
    click.echo(f"\n\nDone in {elapsed / 3600:.2f} hours.")
    click.echo(f"Results saved to: {results_file.resolve()}")


if __name__ == "__main__":
    main()
