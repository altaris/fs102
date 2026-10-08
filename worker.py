"""Scan a block of discriminants, with the sieve on the GPU.

The worker scans block N, the discriminant magnitudes in [N B, (N + 1) B - 1]
with B = BLOCK_SIZE, and writes its dataset file, see worker.c. The residues of
the combined wheel are the sums WHEEL_TERMS_0[i0] + ... + WHEEL_TERMS_3[i3] mod
WHEEL_SIZE (see tables.h), and a row is the residues with the same (i0, i1,
i2). The GPU sieves every residue of every row with the sieve primes, and only
keeps, for each row, whether one of its candidates survives. Survivors are
rare: the C half of the worker, out/libworker.so, sieves these few rows again
and decides their survivors, in increasing order of (i0, i1, i2), so the
dataset file is the same as if C had scanned every row. The GPU sieve is only a
filter: C decides every discriminant.

The GPU sieve is a Pallas kernel, with the tables of out/tables.npz, which
make_tables.py generates with the tables.h of out/libworker.so.
"""

import ctypes
import sys
from functools import partial
from pathlib import Path

import click
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

# The masks are 64-bit words
jax.config.update("jax_enable_x64", True)

OUT = Path(__file__).parent / "out"

# The tile of a program of the kernel: ROWS rows, by COLUMNS residues of each.
# Measured on an RTX 4090: larger tiles run out of registers.
ROWS = 4
COLUMNS = 256


def sieve_kernel(
    s_ref: jax.Ref,
    s_mod_ref: jax.Ref,
    t_ref: jax.Ref,
    t_mod_ref: jax.Ref,
    masks_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    wheel_size: int,
    primes: list[int],
    max_prime: int,
) -> None:
    """Flag the rows of a tile that hold a survivor of the sieve.

    The residues of the tile are the r = s + t mod W, for s a row sum
    WHEEL_TERMS_0[i0] + WHEEL_TERMS_1[i1] + WHEEL_TERMS_2[i2] mod W and t a
    term WHEEL_TERMS_3[i3], with W the wheel size. As in worker_scan_row(),
    each r stands for the 64 candidates of the block, and their word is ANDed
    with the masks of r mod p, for each sieve prime p. r mod p is computed in
    32 bits from s mod p and t mod p: r = s + t, minus W if s + t >= W.

    Args:
        s_ref: The row sums s of the tile, (ROWS,).
        s_mod_ref: The s mod p, for each sieve prime p, (num primes, ROWS).
        t_ref: The terms t of the tile, (COLUMNS,), padded with W past the
            last term: the padding is ignored.
        t_mod_ref: The t mod p, for each sieve prime p, (num primes, COLUMNS).
        masks_ref: The sieve masks of the block, flattened, one row of
            max_prime per sieve prime, see shifted_masks().
        out_ref: Set to 1 for the rows of the tile with a survivor among its
            COLUMNS residues, and 0 for the others, (ROWS,).
        wheel_size: The wheel size W.
        primes: The sieve primes.
        max_prime: The row length of masks_ref.

    """
    s = s_ref[...]
    t = t_ref[...]
    wraps = t[None, :] >= (jnp.int64(wheel_size) - s)[:, None]
    word = jnp.full((ROWS, COLUMNS), jnp.int64(-1))
    for i, p in enumerate(primes):
        x = s_mod_ref[i, :][:, None] + t_mod_ref[i, :][None, :]
        x = x + jnp.where(wraps, jnp.int32(-wheel_size % p), jnp.int32(0))
        # x < 3p
        x = jnp.where(x >= p, x - p, x)
        x = jnp.where(x >= p, x - p, x)
        word = word & masks_ref[i * max_prime + x]
    word = jnp.where(t[None, :] < jnp.int64(wheel_size), word, jnp.int64(0))
    out_ref[...] = jnp.max((word != 0).astype(jnp.int32), axis=1)


class Sieve:
    """The GPU sieve of a block, over the rows of tables.npz."""

    def __init__(self, tables: dict[str, np.ndarray], block: int) -> None:
        """Prepare the sieve of block, see shifted_masks()."""
        self.wheel_size = int(tables["wheel_size"])
        self.terms = [tables[f"wheel_terms_{i}"] for i in range(4)]
        self.primes = [int(p) for p in tables["sieve_primes"]]
        max_prime = tables["sieve_masks"].shape[1]
        masks = shifted_masks(tables, block * 64 * self.wheel_size)
        self.masks = jnp.asarray(masks.ravel().view(np.int64))

        # The terms of the last wheel, padded up to a multiple of COLUMNS
        t = self.terms[3]
        n_padded = -(-len(t) // COLUMNS) * COLUMNS
        padded = np.full(n_padded, self.wheel_size, dtype=np.uint64)
        padded[: len(t)] = t
        self.t = jnp.asarray(padded.view(np.int64))
        self.t_mod = jnp.asarray(
            np.stack([padded % p for p in self.primes]).astype(np.int32)
        )

        self.n_rows = len(self.terms[1]) * len(self.terms[2])
        if self.n_rows % ROWS != 0:
            msg = f"{self.n_rows} rows per i0, not a multiple of {ROWS}"
            raise click.ClickException(msg)
        kernel = partial(
            sieve_kernel,
            wheel_size=self.wheel_size,
            primes=self.primes,
            max_prime=max_prime,
        )
        n_column_tiles = n_padded // COLUMNS
        n_primes = len(self.primes)
        self.call = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct(
                (n_column_tiles, self.n_rows), jnp.int32
            ),
            grid=(self.n_rows // ROWS, n_column_tiles),
            in_specs=[
                pl.BlockSpec((ROWS,), lambda r, _: (r,)),
                pl.BlockSpec((n_primes, ROWS), lambda r, _: (0, r)),
                pl.BlockSpec((COLUMNS,), lambda _, c: (c,)),
                pl.BlockSpec((n_primes, COLUMNS), lambda _, c: (0, c)),
                pl.BlockSpec(self.masks.shape, lambda _r, _c: (0,)),
            ],
            out_specs=pl.BlockSpec((None, ROWS), lambda r, c: (c, r)),
        )

    @partial(jax.jit, static_argnums=0)
    def _flags(self, s: jax.Array) -> jax.Array:
        s_mod = jnp.stack([(s % p).astype(jnp.int32) for p in self.primes])
        flags = self.call(s, s_mod, self.t, self.t_mod, self.masks)
        return jnp.any(flags != 0, axis=0)

    def row_flags(self, i0: int) -> jax.Array:
        """Flag the rows (i0, i1, i2) that hold a survivor.

        Returns the flags of the rows in increasing order of (i1, i2), as a
        device array: the computation is asynchronous until it is read.
        """
        w = np.uint64(self.wheel_size)
        s = (self.terms[0][i0] + self.terms[1]) % w
        s = ((s[:, None] + self.terms[2][None, :]) % w).ravel()
        return self._flags(jnp.asarray(s.view(np.int64)))


def shifted_masks(tables: dict[str, np.ndarray], base: int) -> np.ndarray:
    """Return the sieve masks of the block that starts at base.

    Row j is SIEVE_MASKS[j] rotated by the phase b_p = base mod p of the
    block, for the sieve prime p, as in shift_sieve_masks() of worker.c: the
    masks of base + r are at r mod p.
    """
    masks = tables["sieve_masks"].copy()
    for j, p in enumerate(int(p) for p in tables["sieve_primes"]):
        masks[j, :p] = np.roll(masks[j, :p], -(base % p))
    return masks


def load_library() -> ctypes.CDLL:
    """Load out/libworker.so, see worker.c."""
    lib = ctypes.CDLL(str(OUT / "libworker.so"))
    lib.worker_max_block.restype = ctypes.c_uint64
    lib.worker_wheel_size.restype = ctypes.c_uint64
    lib.worker_begin.argtypes = [ctypes.c_uint64, ctypes.c_char_p]
    lib.worker_begin.restype = ctypes.c_int
    lib.worker_scan_row.argtypes = [ctypes.c_int] * 3
    lib.worker_scan_row.restype = None
    lib.worker_end.restype = ctypes.c_int
    return lib


@click.command()
@click.argument("block", type=click.IntRange(min=0))
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
def main(block: int, output: Path) -> None:
    """Scan block BLOCK, and write its dataset file to OUTPUT.

    Prints the FS discriminants it finds on stdout, one per line, in
    hexadecimal.
    """
    lib = load_library()
    tables = dict(np.load(OUT / "tables.npz"))
    if int(tables["wheel_size"]) != lib.worker_wheel_size():
        msg = "out/tables.npz and out/libworker.so disagree, run make"
        raise click.ClickException(msg)
    if block > lib.worker_max_block():
        msg = f"The block must be in [0, {lib.worker_max_block()}]"
        raise click.BadParameter(msg, param_hint="BLOCK")

    sieve = Sieve(tables, block)
    n_rows_2 = len(sieve.terms[2])
    if lib.worker_begin(block, str(output).encode()) != 0:
        sys.exit(1)

    def scan_rows(i0: int, flags: jax.Array) -> None:
        for j in np.flatnonzero(np.asarray(flags)):
            lib.worker_scan_row(i0, int(j) // n_rows_2, int(j) % n_rows_2)

    # The GPU sieves i0 while the CPU scans the rows of i0 - 1
    previous = None
    for i0 in range(len(sieve.terms[0])):
        flags = sieve.row_flags(i0)
        if previous is not None:
            scan_rows(*previous)
        previous = (i0, flags)
    scan_rows(*previous)

    if lib.worker_end() != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
