r"""Run the worker in parallel over blocks of discriminants, one per GPU.

The worker scans block $N$, the discriminant magnitudes in
$[N B, (N + 1) B - 1]$, where $B$ = `BLOCK_SIZE`, `BLOCK_N_PERIODS` periods
of its wheel, is read from `tables.npz`, generated with the `tables.h` the
worker is compiled with. Each block gets its own dataset file in `blocks/`,
see `block_path`: together, these files form the dataset. A block is done when
its file exists, since the file only appears once the worker succeeded: there
is no other record of the done blocks.

Machines can share the blocks with `--machine`: each machine runs the blocks
$N$ with $N \bmod n$ in its residues. Merging their `blocks/` (and
`fsd-*.txt`) merges the results.
"""

import os
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from decimal import Decimal, InvalidOperation
from pathlib import Path

import click
import numpy as np

D_MAX = 10**33
"""Largest supported discriminant magnitude"""

BLOCK_FILENAME_N_DIGITS = 12
"""Output files are named `X...X.bin` with that many digits"""


def _parse_int(
    _ctx: click.Context, _param: click.Parameter, text: str | None
) -> int | None:
    """Parse a text into a `Decimal` and assert that it's int and finite."""
    if text is None:
        return None
    msg = f"{text} is not a nonnegative integer such as 123 or 1e22"
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise click.BadParameter(msg) from None
    is_integer = value.is_finite() and value == value.to_integral_value()
    if not is_integer or value < 0:
        raise click.BadParameter(msg)
    return int(value)


def _parse_machine(
    _ctx: click.Context, _param: click.Parameter, text: str
) -> tuple[frozenset[int], int]:
    """Parse `--machine i1,i2,...:n` into its residues and its modulus $n$."""
    msg = f"{text} is not of the form i1,i2,...:n, with 0 <= ij < n"
    try:
        residues_text, n_text = text.split(":")
        residues = frozenset(int(i) for i in residues_text.split(","))
        n = int(n_text)
    except ValueError:
        raise click.BadParameter(msg) from None
    if n < 1 or not all(0 <= i < n for i in residues):
        raise click.BadParameter(msg)
    return residues, n


def read_tables(tables_path: Path) -> tuple[int, int, int]:
    """Read the wheel modulus, periods per block and sieve primes count.

    They are read from `tables.npz` and returned as Python ints: the block
    size, the product of the first two, exceeds $64$ bits, where numpy
    integers would silently wrap around.
    """
    with np.load(tables_path) as arrays:
        return (
            int(arrays["wheel_modulus"]),
            int(arrays["block_n_periods"]),
            len(arrays["sieve_primes"]),
        )


def available_gpus() -> list[str]:
    """Return the indices of the GPUs of the machine, from `nvidia-smi`."""
    lines = subprocess.run(
        ["nvidia-smi", "--list-gpus"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [str(i) for i, line in enumerate(lines) if line.strip()]


def block_path(blocks_dir: Path, block: int) -> Path:
    """Return the dataset file of a block.

    Its name is the index of the block, padded to `BLOCK_FILENAME_N_DIGITS`
    digits. It sits in nested directories named after the digits before the
    last $3$, $3$ at a time from the right, so that a directory holds at most
    $1000$ entries:

    >>> block_path(Path("blocks"), 1234567)
    PosixPath('blocks/000/001/234/000001234567.bin')
    """
    name = f"{block:0{BLOCK_FILENAME_N_DIGITS}d}"
    directories = []
    prefix = name[:-3]
    while prefix:
        directories.insert(0, prefix[-3:])
        prefix = prefix[:-3]
    return blocks_dir.joinpath(*directories, f"{name}.bin")


def job(
    binary_path: str, gpu: str, block: int, output: Path
) -> tuple[Path, Path, list[int]]:
    """Invoke the worker binary on a block, on the GPU `gpu`.

    Returns:
        `(temporary file, output, fsds)`.

    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    cmd = [binary_path, str(block), str(tmp_output)]
    fsds = []
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    with subprocess.Popen(  # noqa: S603
        cmd, stdout=subprocess.PIPE, text=True, env=env
    ) as worker:
        assert worker.stdout is not None  # noqa: S101 (stdout=PIPE)
        for line in worker.stdout:
            d = int(line, 16)
            fsds.append(d)
            click.echo(f"FS discriminant found: {d}")
    if worker.returncode != 0:
        click.echo(f"[ERROR] Worker failed on block {block}", err=True)
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    return tmp_output, output, fsds


def save_fsds(path: Path, fsds: list[int]) -> None:
    """Append FS discriminants to `path`, one per line."""
    with path.open("a") as f:
        f.writelines(f"{d}\n" for d in fsds)


def show_header(lines: dict[str, str]) -> None:
    """Print the settings of the run, one `name : value` per line."""
    width = max(map(len, lines))
    click.echo("=" * 75)
    for name, value in lines.items():
        click.echo(f"{name:<{width}} : {value}")
    click.echo("=" * 75)
    click.echo()


def show_progress(
    n_done: int,
    n_skipped: int,
    n_total: int,
    n_fsds: int,
    block_size: int,
    elapsed: float,
) -> None:
    r"""Rewrite the progress line, after the `n_done`-th block of this run.

    The speed is the average since the start of the run: `n_done` blocks in
    `elapsed` seconds, in discriminants per second (d/s). A block holds
    `block_size / 2` discriminants: the $D$ with $-D \equiv 0, 1 \bmod 4$,
    exactly half of them since `block_size` is a multiple of $4$.
    """
    n_all_done = n_skipped + n_done
    speed = n_done * (block_size // 2) / elapsed
    eta_sec = (n_total - n_all_done) * elapsed / n_done
    click.echo(
        f"\r[{n_all_done / n_total * 100:5.1f}%] "
        f"{n_all_done}/{n_total} blocks | "
        f"Speed: {speed:.2e} d/s | "
        f"ETA: {eta_sec / 3600:5.2f}h | "
        f"New FSDs: {n_fsds}",
        nl=False,
    )


def resolve_end_block(
    end_block: int | None, end: int | None, block_size: int
) -> int:
    """Return the end block, not inclusive, from `--end-block` or `--end`.

    Without either, `end` is $10^{20}$. The blocks before the end block are the
    ones that end at or below `end`.
    """
    if end_block is not None and end is not None:
        msg = "--end and --end-block are mutually exclusive"
        raise click.UsageError(msg)
    if end_block is None:
        end = 10**20 if end is None else end
        if end > D_MAX:
            msg = "The end must be at or below 1e33"
            raise click.BadParameter(msg, param_hint="--end")
        end_block = (end + 1) // block_size
    n_blocks_max = (D_MAX + 1) // block_size
    if end_block > n_blocks_max:
        msg = f"Blocks must end at or below 1e33, i.e. <= {n_blocks_max}"
        raise click.BadParameter(msg, param_hint="--end / --end-block")
    if end_block > 10**BLOCK_FILENAME_N_DIGITS:
        msg = (
            f"Block indices must have at most {BLOCK_FILENAME_N_DIGITS} digits"
        )
        raise click.BadParameter(msg, param_hint="--end / --end-block")
    return end_block


@click.command()
@click.option(
    "--start-block",
    type=click.IntRange(min=0),
    default=0,
    help="First block (default: 0)",
)
@click.option(
    "--end-block",
    type=click.IntRange(min=0),
    default=None,
    help="End block, not inclusive (default: from --end)",
)
@click.option(
    "--end",
    type=str,
    default=None,
    callback=_parse_int,
    help=(
        "Scan the blocks that end at or below this magnitude, e.g. 1e22 "
        "(default: 1e20); not with --end-block"
    ),
)
@click.option(
    "--gpus",
    type=str,
    default=None,
    help="Comma-separated GPU indices, one worker each (default: all GPUs)",
)
@click.option(
    "--binary",
    type=click.Path(exists=True),  # don't need it as a pathlib.Path
    default="./out/worker",
    help="Path to compiled C worker binary",
)
@click.option(
    "--tables",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default="./out/tables.npz",
    help="The tables.npz of the worker, for its block size",
)
@click.option(
    "--machine",
    type=str,
    default="0:1",
    callback=_parse_machine,
    help=(
        "Run the blocks N with N mod n in i1, i2, ..., given as i1,i2,...:n "
        "(default: 0:1, all the blocks)"
    ),
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default="./results",
    help="Directory for state and output files",
)
def main(
    start_block: int,
    end_block: int | None,
    end: int | None,
    gpus: str | None,
    binary: str,
    tables: Path,
    machine: tuple[frozenset[int], int],
    output_dir: Path,
) -> None:
    """Build the witness dataset of the blocks in [start_block, end_block)."""
    wheel_modulus, block_n_periods, n_sieve_primes = read_tables(tables)
    block_size = block_n_periods * wheel_modulus

    end_block = resolve_end_block(end_block, end, block_size)

    blocks_dir = output_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    residues, n = machine
    machine_str = f"{','.join(map(str, sorted(residues)))}:{n}"
    fsd_file = output_dir / f"fsd-{machine_str}.txt"

    gpu_list = available_gpus() if gpus is None else gpus.split(",")

    show_header(
        {
            "Blocks": f"[{start_block}, {end_block})",
            "Search range": (
                f"[{start_block * block_size:,}, {end_block * block_size:,})"
            ),
            "Wheel modulus": f"{wheel_modulus:,}",
            "Periods per block": f"{block_n_periods}",
            "Block size": f"{block_size:,}",
            "Sieve primes": f"{n_sieve_primes}",
            "Machine": machine_str,
            "GPUs": ", ".join(gpu_list),
        }
    )

    n_total = sum(
        len(range(start_block + (i - start_block) % n, end_block, n))
        for i in residues
    )
    n_done, n_skipped, n_fsds = 0, 0, 0

    def todo() -> Iterator[tuple[int, Path]]:
        """Yield the blocks of this machine that are not done, and their file.

        The block files are checked lazily, as blocks are requested, so memory
        stays constant.
        """
        nonlocal n_skipped
        for block in range(start_block, end_block):
            if block % n not in residues:
                continue
            output = block_path(blocks_dir, block)
            if output.exists():
                n_skipped += 1
                continue
            yield block, output

    jobs = todo()
    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as pool:
        running: dict[Future[tuple[Path, Path, list[int]]], str] = {}

        def start_next(gpu: str) -> None:
            """Start the next block on `gpu`, if any is left."""
            if arg := next(jobs, None):
                future = pool.submit(job, binary, gpu, *arg)
                running[future] = gpu

        for gpu in gpu_list:
            start_next(gpu)
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                gpu = running.pop(future)
                tmp_output, output, fsds = future.result()

                # Save the FSDs BEFORE renaming the temporary output and
                # marking the block as done
                save_fsds(fsd_file, fsds)
                tmp_output.replace(output)

                n_done += 1
                n_fsds += len(fsds)
                elapsed = time.perf_counter() - start_time
                show_progress(
                    n_done, n_skipped, n_total, n_fsds, block_size, elapsed
                )

                start_next(gpu)

    elapsed = time.perf_counter() - start_time
    click.echo(f"\n\nDone in {elapsed / 3600:.2f} hours.")
    click.echo(f"Block files saved to: {blocks_dir.resolve()}")
    click.echo(f"FS discriminants saved to: {fsd_file.resolve()}")


if __name__ == "__main__":
    main()
