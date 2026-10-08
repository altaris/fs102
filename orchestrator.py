"""Run the worker in parallel over blocks of discriminants, one per GPU.

The worker scans block N, the discriminant magnitudes in [N B, (N + 1) B - 1],
where B = BLOCK_SIZE, 64 periods of its wheels, is read from tables.npz,
generated with the tables.h the worker is compiled with. Each block gets its
own dataset file in blocks/, see block_path(): together, these files form the
dataset.
"""

import os
import queue
import subprocess
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import click
import numpy as np
from joblib import Parallel, delayed

# The largest supported discriminant magnitude, D_MAX_LIMIT in forms.h: the
# worker only takes the blocks that end at or below it
D_MAX = 10**33

# The number of digits of the names of the dataset files, see block_path()
BLOCK_DIGITS = 12


def read_block_size(tables_path: Path) -> int:
    """Read BLOCK_SIZE = 64 WHEEL_SIZE from the tables.npz of the worker."""
    return 64 * int(np.load(tables_path)["wheel_size"])


def parse_magnitude(
    _ctx: click.Context, _param: click.Parameter, text: str | None
) -> int | None:
    """Parse a discriminant magnitude, for --end.

    Accepts an integer written in decimal, like 123, or with an exponent, like
    1e22, without rounding: 1.5e3 is 1500, but 1.5 is rejected.
    """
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


def available_gpus() -> list[str]:
    """Return the indices of the GPUs of the machine, from nvidia-smi."""
    lines = subprocess.run(
        ["nvidia-smi", "--list-gpus"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [str(i) for i, line in enumerate(lines) if line.strip()]


def block_path(blocks_dir: Path, block: int) -> Path:
    """Return the dataset file of a block.

    Its name is the index of the block, padded to BLOCK_DIGITS digits. It sits
    in nested directories named after the digits before the last 3, 3 at a
    time from the right, so that a directory holds at most 1000 entries:

    >>> block_path(Path("blocks"), 1234567)
    PosixPath('blocks/000/001/234/000001234567.bin')
    """
    name = f"{block:0{BLOCK_DIGITS}d}"
    directories = []
    prefix = name[:-3]
    while prefix:
        directories.insert(0, prefix[-3:])
        prefix = prefix[:-3]
    return blocks_dir.joinpath(*directories, f"{name}.bin")


def job(
    binary_path: str, gpus: queue.Queue[str], block: int, output: Path
) -> tuple[int, list[int]]:
    """Invoke the worker binary on a block, on a free GPU.

    The binary runs on the GPU it takes from gpus, and gives back when it is
    done. It writes the dataset of the block as it goes, to a temporary
    file that only replaces output once the binary succeeded, so an existing
    output is never partial. It also prints one FS discriminant per line, in
    hexadecimal, which are reported in decimal as they come.

    Returns (block, fs_discriminants).
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    cmd = [binary_path, str(block), str(tmp_output)]
    fs_discriminants = []
    gpu = gpus.get()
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
        gpus.put(gpu)
    if worker.returncode != 0:
        click.echo(f"[ERROR] Worker failed on block {block}", err=True)
        raise subprocess.CalledProcessError(worker.returncode, cmd)
    tmp_output.replace(output)
    return block, fs_discriminants


def load_done_file(path: Path) -> set[int]:
    """Read the block indices in path.

    The file lists inclusive ranges of block indices, one "first last" per
    line, see save_blocks().
    """
    if not path.exists():
        return set()
    blocks = set()
    for line in path.read_text().splitlines():
        if line.strip():
            first, last = map(int, line.split())
            blocks.update(range(first, last + 1))
    return blocks


def save_done_file(path: Path, blocks: set[int]) -> None:
    """Write block indices to path, as inclusive ranges.

    Each line is a maximal range "first last" of consecutive blocks, in
    increasing order: e.g. the blocks 0 to 18 and 21 to 33 give the lines
    "0 18" and "21 33". Writes to a temporary file first so that a crash never
    leaves path half-written.
    """
    ranges: list[list[int]] = []
    for n in sorted(blocks):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text("".join(f"{first} {last}\n" for first, last in ranges))
    tmp_path.replace(path)


def save_fs_discriminants(path: Path, fs_discriminants: list[int]) -> None:
    """Append FS discriminants to path, one per line."""
    with path.open("a") as f:
        f.writelines(f"{d}\n" for d in fs_discriminants)


def resolve_end_block(
    end_block: int | None, end: int | None, block_size: int
) -> int:
    """Return the end block, not inclusive, from --end-block or --end.

    Without either, end is 1e20. The blocks before the end block are the ones
    that end at or below end.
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
    if end_block > 10**BLOCK_DIGITS:
        msg = f"Block indices must have at most {BLOCK_DIGITS} digits"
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
    callback=parse_magnitude,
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
    output_dir: Path,
) -> None:
    """Build the witness dataset of the blocks in [start_block, end_block)."""
    block_size = read_block_size(tables)
    end_block = resolve_end_block(end_block, end, block_size)

    blocks_dir = output_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    done_file = output_dir / "done.txt"
    fsd_file = output_dir / "fsd.txt"

    blocks = range(start_block, end_block)
    done = load_done_file(done_file)
    todo = [n for n in blocks if n not in done]

    gpu_list = available_gpus() if gpus is None else gpus.split(",")
    free_gpus: queue.Queue[str] = queue.Queue()
    for gpu in gpu_list:
        free_gpus.put(gpu)

    click.echo("==================================================")
    click.echo(f" Blocks       : [{start_block}, {end_block})")
    click.echo(
        f" Search Range : [{start_block * block_size:,}, "
        f"{end_block * block_size:,})"
    )
    click.echo(f" Block Size   : {block_size:,}")
    click.echo(f" GPUs         : {', '.join(gpu_list)}")
    click.echo("==================================================\n")

    # The progress is over all the blocks, counting those done by previous
    # runs, while the speed and the ETA only count this run
    n_total = len(blocks)
    n_done_before = n_total - len(todo)
    n_fs_discriminants = 0

    jobs = (
        delayed(job)(binary, free_gpus, n, block_path(blocks_dir, n))
        for n in todo
    )
    # Threads: each job only waits on its worker process, and they share the
    # queue of free GPUs
    executor = Parallel(
        n_jobs=len(gpu_list), prefer="threads", return_as="generator"
    )
    start_time = time.perf_counter()
    results = executor(jobs)

    for n_done, (block, fs_discriminants) in enumerate(results, start=1):
        n_fs_discriminants += len(fs_discriminants)
        save_fs_discriminants(fsd_file, fs_discriminants)
        done.add(block)
        save_done_file(done_file, done)

        elapsed = time.perf_counter() - start_time
        speed = n_done * block_size / elapsed
        eta_sec = (len(todo) - n_done) * elapsed / n_done
        click.echo(
            f"\r[{(n_done_before + n_done) / n_total * 100:5.1f}%] "
            f"{n_done_before + n_done}/{n_total} blocks | "
            f"Speed: {speed / 1e12:6.2f} Td/s | "
            f"ETA: {eta_sec / 3600:5.2f}h | "
            f"New FSDs: {n_fs_discriminants}",
            nl=False,
        )

    elapsed = time.perf_counter() - start_time
    click.echo(f"\n\nDone in {elapsed / 3600:.2f} hours.")
    click.echo(f"Block files saved to: {blocks_dir.resolve()}")
    click.echo(f"FS discriminants saved to: {fsd_file.resolve()}")


if __name__ == "__main__":
    main()
