"""Generate tables.h, the precomputed constant tables used by the C worker.

The primes are those with a file P.txt in the roots directory, written by
compute_roots.py, and their square roots are read from these files rather than
computed here. Everything else is derived from them.
"""

from collections.abc import Iterable
from itertools import pairwise
from math import prod
from pathlib import Path

import click


def find_primes(roots_dir: Path) -> list[int]:
    """Return the primes P with a file roots_dir/P.txt, in increasing order."""
    primes = []
    for path in roots_dir.glob("*.txt"):
        if not path.stem.isdigit():
            msg = f"{path} is not named after a prime"
            raise click.ClickException(msg)
        primes.append(int(path.stem))
    return sorted(primes)


def read_roots(roots_dir: Path, p: int) -> list[list[int]]:
    """Read the square roots of -r modulo p, for each r in [0, p).

    Reads roots_dir/p.txt, as written by compute_roots.py: the r-th list
    holds the b in [0, p) with b^2 + r = 0 mod p, in increasing order.
    """
    path = roots_dir / f"{p}.txt"
    if not path.is_file():
        msg = f"{path} is missing, run compute_roots.sh"
        raise click.ClickException(msg)
    roots = []
    for r, line in enumerate(path.read_text().splitlines()):
        first, *rest = line.split()
        if int(first) != r:
            msg = f"{path}: line {r + 1} is for r = {first}, not {r}"
            raise click.ClickException(msg)
        roots.append([] if rest == ["-"] else [int(b) for b in rest])
    if len(roots) != p:
        msg = f"{path} has {len(roots)} lines, not {p}"
        raise click.ClickException(msg)
    return roots


def wheel_offsets(
    wheel_primes: list[int], all_roots: dict[int, list[list[int]]]
) -> tuple[int, list[int]]:
    """Return the wheel size and the sorted offsets kept by the wheel.

    The kept offsets are the k in [0, wheel size) with k = 0, 3 mod 4, k not
    0, 12 mod 16 (type C2: -k / 4 is a discriminant), k not 7 mod 8 (type P
    at 2, see has_type_p_witness() in forms.c), k not 0 mod 9 (type C3: -k / 9
    is a discriminant), and -k a zero or non-square mod each wheel prime. The
    wheel size is thus 16 * 3 times the product of the wheel primes. Builds the
    wheel one modulus at a time, 9 for the wheel prime 3: each modulus m
    extends the offsets o mod M to o + k * M mod M * m for k in [0, m),
    keeping those m does not rule out.
    """
    if wheel_primes[:1] != [3]:
        msg = "The wheel needs 3, for the residues mod 9"
        raise click.ClickException(msg)
    # The residues mod 16 that are
    # - 0, 3 mod 4 (valid discriminant) but NOT
    # - 0, 12 mod 16 (would have 4|D and D/4 a valid discriminant)
    # - 7, 15 mod 16, i.e. 7 mod 8 (type P at p=2, Swift test (a))
    size = 16
    offsets = [3, 4, 8, 11]
    for p in wheel_primes:
        roots = all_roots[p]
        # r = 0 or -r a non-square mod p
        kept_residues = [r for r in range(p) if r == 0 or not roots[r]]
        m = p
        if p == 3:
            # Lift to mod 9, and drop 0 mod 9 (would have 9|D and D/9 a valid
            # discriminant)
            m = 9
            kept_residues = [r for r in range(1, 9) if r % 3 in kept_residues]
        by_residue: list[list[int]] = [[] for _ in range(m)]
        for o in offsets:
            by_residue[o % m].append(o)
        next_offsets = []
        for k in range(m):
            shift = k * size
            for r in kept_residues:
                next_offsets.extend(
                    o + shift for o in by_residue[(r - shift) % m]
                )
        offsets = sorted(next_offsets)
        size *= m
    return size, offsets


def filter_bits(
    filter_primes: list[int], all_roots: dict[int, list[list[int]]]
) -> tuple[int, list[int]]:
    """Return the filter modulus M and the filter bitmap, as 64-bit words.

    Bit r (bit r % 64 of word r // 64) is set iff -r is a nonzero square mod
    one of filter_primes, for r in [0, M) with M the product of filter_primes.
    """
    modulus = prod(filter_primes)
    # rules_out[i][s]: -s is a nonzero square mod filter_primes[i]
    rules_out = []
    for p in filter_primes:
        roots = all_roots[p]
        rules_out.append([s != 0 and bool(roots[s]) for s in range(p)])
    words = [0] * ((modulus + 63) // 64)
    for r in range(modulus):
        if any(rules_out[i][r % p] for i, p in enumerate(filter_primes)):
            words[r // 64] |= 1 << (r % 64)
    return modulus, words


def c_uint_type(max_value: int) -> str:
    """Return the smallest C unsigned integer type holding max_value."""
    for bits in (8, 16, 32, 64):
        if max_value < 2**bits:
            return f"uint{bits}_t"
    msg = f"{max_value} does not fit in 64 bits"
    raise ValueError(msg)


def c_array(values: Iterable[object]) -> str:
    """Format values as the body of a C array initializer, on one line."""
    return ", ".join(map(str, values))


def header(
    primes: list[int],
    all_roots: dict[int, list[list[int]]],
    n_wheel_primes: int,
    n_filter_primes: int,
) -> str:
    """Return the contents of tables.h.

    The wheel is built over the n_wheel_primes smallest primes, and the filter
    over the n_filter_primes next ones.
    """
    max_prime = max(primes)
    wheel_size, offsets = wheel_offsets(primes[:n_wheel_primes], all_roots)
    # The gap from each offset to the next one, the last one wrapping around
    # to the first offset of the next turn
    gaps = [b - a for a, b in pairwise(offsets)]
    gaps.append(offsets[0] + wheel_size - offsets[-1])
    if max(gaps) >= 2**16:
        msg = (
            f"Wheel gap {max(gaps)} does not fit in uint16_t, "
            "use fewer wheel primes"
        )
        raise click.ClickException(msg)
    filter_primes = primes[n_wheel_primes : n_wheel_primes + n_filter_primes]
    filter_m, filter_words = filter_bits(filter_primes, all_roots)
    root_type = c_uint_type(max_prime - 1)

    # One row per prime, padded up to MAX_PRIME with empty root lists
    roots_rows = []
    num_roots_rows = []
    for p in primes:
        roots = all_roots[p]
        padded = roots + [[]] * (max_prime - len(roots))
        pairs = ("{" + c_array([*r, 0, 0][:2]) + "}" for r in padded)
        roots_rows.append("{" + c_array(pairs) + "}")
        num_roots_rows.append("{" + c_array(len(r) for r in padded) + "}")
    roots_body = c_array(roots_rows)
    num_roots_body = c_array(num_roots_rows)
    gaps_body = c_array(gaps)
    filter_body = c_array(f"UINT64_C(0x{w:016x})" for w in filter_words)

    kept_percent = 100 * len(offsets) / wheel_size
    return f"""\
/*
 * Generated by make_tables.py, do not edit.
 */

#ifndef TABLES_H
#define TABLES_H

#include <stdint.h>

/**
 * The NUM_PRIMES primes of the type P checks, in increasing order.
 */
#define NUM_PRIMES {len(primes)}
#define MAX_PRIME {max_prime}
static const int PRIMES[NUM_PRIMES] = {{{c_array(primes)}}};

/**
 * Square roots of -r modulo PRIMES[i]:
 * ROOTS[i][r][0 .. NUM_ROOTS[i][r] - 1] are the b in [0, p) with
 * b^2 + r = 0 mod p, in increasing order. An odd prime has at most 2.
 */
static const {root_type} ROOTS[NUM_PRIMES][MAX_PRIME][2] = {{{roots_body}}};
static const uint8_t NUM_ROOTS[NUM_PRIMES][MAX_PRIME] = {{{num_roots_body}}};

/**
 * Wheel over 16, 9 and the next WHEEL_PRIMES - 1 primes: its NUM_WHEEL_OFFSETS
 * offsets are the k in [0, WHEEL_SIZE) with k = 0, 3 mod 4, k not 0, 12 mod 16
 * (type C2), k not 7 mod 8 (type P at 2), k not 0 mod 9 (type C3) and -k a
 * zero or non-square mod each wheel prime ({kept_percent:.2f}% of d kept).
 * To save memory, they are stored
 * as gaps: the first offset is WHEEL_FIRST, and WHEEL_GAPS[k] is the gap from
 * the k-th offset to the next one, the last gap wrapping around to WHEEL_FIRST
 * + WHEEL_SIZE.
 */
#define WHEEL_PRIMES {n_wheel_primes}
#define WHEEL_SIZE UINT64_C({wheel_size})
#define NUM_WHEEL_OFFSETS {len(offsets)}
#define WHEEL_FIRST UINT64_C({offsets[0]})
static const uint16_t WHEEL_GAPS[NUM_WHEEL_OFFSETS] = {{{gaps_body}}};

/**
 * Filter over the FILTER_PRIMES primes after the wheel
 * ({", ".join(map(str, filter_primes))}), with FILTER_M their product:
 * bit r of FILTER_BITS (bit r % 64 of FILTER_BITS[r / 64]) is set iff -r is
 * a nonzero square mod one of them, for r in [0, FILTER_M).
 */
#define FILTER_PRIMES {n_filter_primes}
#define FILTER_M UINT64_C({filter_m})
static const uint64_t FILTER_BITS[{len(filter_words)}] = {{{filter_body}}};

/**
 * For d > 4p^2, the type P check at p reduces to "is -d a nonzero square
 * mod p": with b a root, parity-matched to d, the form (p, b, (b^2 + d) / 4p)
 * has c > p since d > 4p^2, so it is a witness iff 0 < |b| < p, i.e. iff p
 * does not divide d (otherwise b = 0 or |b| = p). Above FAST_D_MIN this holds
 * for all PRIMES.
 */
#define FAST_D_MIN ((uint64_t)4 * MAX_PRIME * MAX_PRIME + 1)
#endif
"""


@click.command()
@click.option(
    "--roots-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default="roots",
    help="Directory of the P.txt files of compute_roots.py (default: roots)",
)
@click.option(
    "--wheel-primes",
    "n_wheel_primes",
    type=click.IntRange(min=0),
    required=True,
    help="Number of smallest primes the wheel is built over",
)
@click.option(
    "--filter-primes",
    "n_filter_primes",
    type=click.IntRange(min=0),
    required=True,
    help="Number of primes after the wheel checked with one lookup",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default="tables.h",
    help="Generated header (default: tables.h)",
)
def main(
    roots_dir: Path, n_wheel_primes: int, n_filter_primes: int, output: Path
) -> None:
    """Generate the tables for the primes of the roots directory."""
    primes = find_primes(roots_dir)
    if n_wheel_primes + n_filter_primes > len(primes):
        msg = (
            f"{roots_dir} has {len(primes)} primes, the wheel and the filter "
            f"need {n_wheel_primes + n_filter_primes}"
        )
        raise click.ClickException(msg)
    all_roots = {p: read_roots(roots_dir, p) for p in primes}
    output.write_text(
        header(primes, all_roots, n_wheel_primes, n_filter_primes)
    )


if __name__ == "__main__":
    main()
