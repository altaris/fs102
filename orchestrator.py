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
import queue
import subprocess
import time
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import click
import numpy as np
from joblib import Parallel, delayed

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
    binary_path: str,
    gpu: str,
    free_gpus: queue.Queue[str],
    block: int,
    output: Path,
) -> tuple[Path, Path, list[int]]:
    """Invoke the worker binary on a block, on the GPU `gpu`.

    `gpu` goes back in the queue once the worker returns.

    Returns:
        `(temporary file, output, fs_discriminants)`.

    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    cmd = [binary_path, str(block), str(tmp_output)]
    fs_discriminants = []
    try:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        with subprocess.Popen(  # noqa: S603
            cmd, stdout=subprocess.PIPE, text=True, env=env
        ) as worker:
            assert worker.stdout is not None  # noqa: S101 (stdout=PIPE)
            for line in worker.stdout:
                d = int(line, 16)
                fs_discriminants.append(d)
                click.echo(f"FS discriminant found: {d}")
    finally:
        free_gpus.put(gpu)
    if worker.returncode != 0:
        click.echo(f"[ERROR] Worker failed on block {block}", err=True)
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    return tmp_output, output, fs_discriminants


def save_fs_discriminants(path: Path, fs_discriminants: list[int]) -> None:
    """Append FS discriminants to `path`, one per line."""
    with path.open("a") as f:
        f.writelines(f"{d}\n" for d in fs_discriminants)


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
    free_gpus: queue.Queue[str] = queue.Queue()
    for gpu in gpu_list:
        free_gpus.put(gpu)

    click.echo("=" * 75)
    click.echo(f"Blocks            : [{start_block}, {end_block})")
    click.echo(
        f"Search range      : [{start_block * block_size:,}, "
        f"{end_block * block_size:,})"
    )
    click.echo(f"Wheel modulus     : {wheel_modulus:,}")
    click.echo(f"Periods per block : {block_n_periods}")
    click.echo(f"Block size        : {block_size:,}")
    click.echo(f"Sieve primes      : {n_sieve_primes}")
    click.echo(f"Machine           : {machine_str}")
    click.echo(f"GPUs              : {', '.join(gpu_list)}")
    click.echo("=" * 75)
    click.echo()

    n_total = sum(
        len(range(start_block + (i - start_block) % n, end_block, n))
        for i in residues
    )
    n_skipped, n_fsds = 0, 0

    def jobs() -> Iterator[Any]:
        """Yield a job, with a free GPU, for each block not done yet.

        The block files are checked lazily, as jobs are requested, so memory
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
            yield delayed(job)(
                binary, free_gpus.get(), free_gpus, block, output
            )

    executor = Parallel(  # use threads: each job only waits on its worker
        n_jobs=len(gpu_list), prefer="threads", return_as="generator"
    )

    start_time = time.perf_counter()
    results = executor(jobs())
    for n_done, (tmp_output, output, fsds) in enumerate(results, start=1):
        # Save the FSDs BEFORE renaming the temporary output and marking the
        # job as done: a crash in between can only repeat FSDs, never lose them
        save_fs_discriminants(fsd_file, fsds)
        tmp_output.replace(output)

        n_all_done = n_skipped + n_done
        n_fsds += len(fsds)

        elapsed = time.perf_counter() - start_time
        speed = n_done * block_size / elapsed
        eta_sec = (n_total - n_all_done) * elapsed / n_done
        click.echo(
            f"\r[{n_all_done / n_total * 100:5.1f}%] "
            f"{n_all_done}/{n_total} blocks | "
            f"Speed: {speed / 1e12:6.2f} Td/s | "
            f"ETA: {eta_sec / 3600:5.2f}h | "
            f"New FSDs: {n_fsds}",
            nl=False,
        )

    elapsed = time.perf_counter() - start_time
    click.echo(f"\n\nDone in {elapsed / 3600:.2f} hours.")
    click.echo(f"Block files saved to: {blocks_dir.resolve()}")
    click.echo(f"FS discriminants saved to: {fsd_file.resolve()}")


if __name__ == "__main__":
    main()
