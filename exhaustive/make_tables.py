"""Generate the precomputed constant tables of the worker.

They come in two files, generated together so that they always agree:
`tables.h`, compiled into the worker, and `tables.npz`, from which `tables.h`
is built and which the orchestrator reads the wheel modulus from.
"""

from collections.abc import Iterable
from itertools import product
from math import prod
from pathlib import Path

import click
import numpy as np

ODD_PRIMES: list[int] = [
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
    181,
    191,
    193,
    197,
    199,
    211,
    223,
    227,
    229,
    233,
    239,
    241,
    251,
]
r"""Odd primes $p$ of the type $\mathbf{A_p}$ tests."""

SUB_WHEELS = [
    [(37, 1), (41, 1), (43, 1)],
    [(2, 4), (3, 2), (7, 1), (11, 1)],
    [(5, 1), (13, 1), (17, 1)],
    [(19, 1), (23, 1), (29, 1), (31, 1)],
]
r"""
The sub-wheels of the worker's wheel, from outermost to innermost, each given
by the factors of its modulus, as prime-exponent pairs. For example,
`[(2, 4), (3, 2), (7, 1), (11, 1)]` is the sub-wheel of modulus
$2^4 \times 3^2 \times 7 \times 11 = 11088$.
"""

BLOCK_N_PERIODS = 128
r"""
Number of wheel periods in an output block. Thus, a block covers all
discriminants in $[N \times 128 W, (N + 1) \times 128 W - 1]$, where $N$ is the
block index. This also defines the number of bits in the sieving masks, see
`sieve_masks`. This is the default of `--block-n-periods`.
"""


def nonzero_squares_mod(m: int) -> set[int]:
    """Return the set of nonzero squares modulo $m$.

    Args:
        m: The modulus, at least $2$.

    Examples:
        >>> nonzero_squares_mod(7)
        {1, 2, 4}

        Modulo $9$, $3^2 = 6^2 = 0$, and so they are left out:

        >>> nonzero_squares_mod(9)
        {1, 4, 7}

    """
    return {x * x % m for x in range(1, m)} - {0}


def square_roots_mod(m: int) -> list[list[int]]:
    r"""Return the square roots of $-r$ mod $m$, for each $r$ in $[0, m)$.

    Args:
        m: An odd prime.

    Returns:
        A list whose $r$-th element is the list of the $b \in [0, m)$ with
        $b^2 + r \equiv 0 \pmod{m}$, in increasing order. If $r = 0$, the
        corresponding entry is simply `[0]`. If $-r$ is not a square, the
        corresponding entry is an empty list.

    Examples:
        Modulo $5$, we have $1 = 1^2 = 4^2$ and $4 = 2^2 = 3^2$, whereas
        $2$ and $3$ are not squares. Thus,

        >>> square_roots_mod(5)
        [[0], [2, 3], [], [], [1, 4]]

    """
    roots: list[list[int]] = [[] for _ in range(m)]
    for b in range(m):
        roots[-b * b % m].append(b)
    return roots


def suspicious_residues(p: int, e: int) -> list[int]:
    r"""Return the "suspicious" discriminant residues mod $p^e$.

    A suspicious discriminant residue mod $p^e$ is one that a large $D$
    (at least `LARGE_D_MIN`) can have without being ruled out as non-FS by
    having type $\mathbf{A_p}$ or $\mathbf{F}$:

    - For $2^4$,
        - $r = 0$ or $3$ mod $4$ (valid discriminant),
        - ... but $r$ not $0$ or $12$ mod $16$ (type $\mathbf{F_2}$)
        - ... nor $7$ mod $8$ (type $\mathbf{A_2}$, see `has_type_a_witness` in
          `forms.c`)
        so what's left is $\{ 3, 4, 8, 11 \}$;
    - For $p^1$ or $p^2$ with $p$ odd, $-r$ is zero or a non-square mod
      $p$ (otherwise type $\mathbf{A_p}$, since $c > p$ for large $D$);
    - For $p^2$, also $r$ not $0$ mod $p^2$: for $p = 3$, type $\mathbf{F_3}$,
      not FS if $D / 9$ is not, which the worker settles by climbing (see
      `CLIMB_SQUARES`); for $p \geq 5$, never FS once $D > 4 p^4$, since
      $(p^2, p m, (m^2 + D / p^2) / 4)$ is then a witness for a suitable $m$
      (see the type $\mathbf{F_+}$ lemma of the paper), so no climbing.

    Real sus if you ask me.

    Args:
        p: A prime.
        e: Must be $4$ for $p = 2$, otherwise $1$ or $2$.

    Returns:
        The kept residues, in increasing order.

    Examples:
        >>> suspicious_residues(2, 4)
        [3, 4, 8, 11]

        Modulo $5$, $-1 = 4$ and $-4 = 1$ are nonzero squares, so $1$ and $4$
        are excluded:

        >>> suspicious_residues(5, 1)
        [0, 2, 3]

        Modulo $3$, $-2 = 1$ is a nonzero square, so $p = 3$ excludes $\{ 2, 5,
        8 \}$ mod $9$, and $9$ also excludes $0$ (type $\mathbf{F_3}$):

        >>> suspicious_residues(3, 2)
        [1, 3, 4, 6, 7]

    """
    if p == 2:
        return [3, 4, 8, 11]
    sus_af = [r for r in range(p**e) if -r % p not in nonzero_squares_mod(p)]
    if e == 2:
        sus_af.remove(0)
    return sus_af


def lift_residues(
    moduli: list[int], residues: list[list[int]]
) -> list[list[int]]:
    r"""Lift residues mod pairwise coprime moduli $M_i$ to residues mod $M$.

    Given sets of residues $K_i \subseteq \mathbb{Z} / M_i \mathbb{Z}$, lift
    them to sets of residues mod $M = \prod_i M_i$. This is an application of
    the constructive method in the proof of the Chinese remainder theorem.

    Args:
        moduli: The moduli $M_i$, pairwise coprime.
        residues: For each $i$, residues mod $M_i$.

    Returns:
        For each $i$, the lifts of residues in `residues[i]`, in the same
        order.

    Examples:
        >>> lift_residues([3, 4], [[0, 1, 2], [0, 1, 2, 3]])
        [[0, 4, 8], [0, 9, 6, 3]]

    """
    modulus = prod(moduli)
    lifts = []
    for m, rs in zip(moduli, residues, strict=True):
        n = modulus // m
        e = n * pow(n, -1, m)
        lifts.append([r * e % modulus for r in rs])
    return lifts


def wheel(
    factors: list[tuple[int, int]],
) -> tuple[int, list[int]]:
    r"""Return the wheel $(M, K)$ of a sub-wheel modulus $M$.

    $M$ is given by its factors. The suspicious residues mod each factor are
    produced using `suspicious_residues`, and those mod $M$ are the sums of
    their lifts, see `lift_residues`.

    Args:
        factors: The factors of $M$, as prime-exponent pairs: $(2, 4)$ for
            $2^4$, and $(p, e)$ for $p^e$.

    Returns:
        The modulus $M$, and the suspicious residues $r$ mod $M$, in
        increasing order.

    Examples:
        $3$ keeps $0$ and $1$ mod $3$, and $5$ keeps $0$, $2$ and $3$ mod $5$,
        so $M = 3 \times 5$ keeps the $2 \times 3$ residues mod $15$
        with these residues, e.g. $13 \equiv 1 \pmod{3}$ and
        $13 \equiv 3 \pmod{5}$:

        >>> wheel([(3, 1), (5, 1)])
        (15, [0, 3, 7, 10, 12, 13])

    """
    moduli = [p**e for p, e in factors]
    modulus = prod(moduli)
    lifts = lift_residues(
        moduli, [suspicious_residues(p, e) for p, e in factors]
    )
    return modulus, sorted(sum(t) % modulus for t in product(*lifts))


def sieve_masks(
    p: int, wheel_modulus: int, n_periods: int = BLOCK_N_PERIODS, pad: int = 64
) -> list[int]:
    r"""Return the masks of the sieve at the odd prime $p$.

    If `msk = sieve_masks(p, W)` is interpreted as a `(p, n_periods)` boolean
    array (rather than a list of $p$ ints), then `msk[i][k]` is $0$ iff
    $-(i + k W)$ is a nonzero square mod $p$.

    Then, for a large discriminant with magnitude $D$, if $i$ is the residue of
    $D$ mod $p$, then `msk[i][k] == 0` indicates that $-(D + k W)$ is a nonzero
    square mod $p$. If it is, it has type $\mathbf{A_p}$, and $D + k W$ isn't
    FS.

    Args:
        p: An odd prime, not dividing `wheel_modulus`.
        wheel_modulus: The modulus $W$ of the combined wheel.
        n_periods: The number of periods of a block, i.e. of bits per mask.
        pad: The length of the returned list, at least $p$.

    Returns:
        The `n_periods`-bit masks, for $i \in [0, p)$: bit $k$ of the
        $i$-th one is set iff $-(i + k W)$ is not a nonzero square mod $p$.
        They are followed by zeros, up to `pad` entries.

    """
    squares = nonzero_squares_mod(p)
    masks = [
        sum(
            1 << k
            for k in range(n_periods)
            if -(i + k * wheel_modulus) % p not in squares
        )
        for i in range(p)
    ]
    return masks + [0] * (pad - p)


def c_uint_type(x: int) -> str:
    """Return the smallest C unsigned integer type holding `x`.

    Returns:
        `uint8_t`, `uint16_t`, `uint32_t` or `uint64_t`.

    """
    for bits in (8, 16, 32, 64):
        if x < 2**bits:
            return f"uint{bits}_t"
    msg = f"{x} does not fit in 64 bits"
    raise ValueError(msg)


def c_array(values: Iterable[object]) -> str:
    """Format values as the body of a C array initializer, on one line."""
    return ", ".join(map(str, values))


def validate_wheel(
    primes: list[int], sub_wheels: list[list[tuple[int, int]]]
) -> None:
    r"""Various checks to see if `sub_wheels` forms an admissible wheel mod.

    Args:
        primes: The odd primes $p$ for the $\mathbf{A_p}$ tests, in increasing
            order.
        sub_wheels: The factors of the sub-wheel moduli, as in `SUB_WHEELS`.

    """
    large_d_min = 4 * max(primes) ** 2 + 1  # LARGE_D_MIN in tables.h
    factors = [f for w in sub_wheels for f in w]
    for p, e in factors:
        if (p, e) != (2, 4) and (p == 2 or e not in (1, 2)):
            msg = f"Wheel factor {p}^{e} is not 2^4, nor p or p^2 for odd p"
            raise click.ClickException(msg)
        if p >= 5 and e == 2 and 4 * p**4 >= large_d_min:
            msg = f"Wheel factor {p}^2 needs 4 * {p}^4 below LARGE_D_MIN"
            raise click.ClickException(msg)

    wheel_primes = sorted(p for p, _ in factors)
    n_wheel_primes = len(wheel_primes) - 1  # the odd ones
    if wheel_primes != [2, *primes[:n_wheel_primes]]:
        msg = (
            "The sub-wheels must hold 2 and the smallest odd primes, each "
            f"once, not the primes {wheel_primes}"
        )
        raise click.ClickException(msg)

    wheel_modulus = prod(p**e for p, e in factors)
    if wheel_modulus <= large_d_min:
        msg = f"Wheel modulus {wheel_modulus} must be above LARGE_D_MIN"
        raise click.ClickException(msg)
    if 2 * wheel_modulus >= 2**64:
        msg = f"Wheel modulus {wheel_modulus} is too large for 64 bits"
        raise click.ClickException(msg)


def header(
    primes: list[int],
    sub_wheels: list[list[tuple[int, int]]],
    tables: dict[str, np.ndarray],
) -> str:
    r"""Return the contents of `tables.h`.

    Args:
        primes: The odd primes $p$ for the $\mathbf{A_p}$ tests, in increasing
            order.
        sub_wheels: The factors of the sub-wheel moduli, from outermost to
            innermost, as in `SUB_WHEELS`, checked with `validate_wheel`.
        tables: The tables of the wheels and the sieve, see `make_tables`:
            `tables.h` holds them too, along with the square root tables.

    Returns:
        The C header as a string.

    """
    max_prime = max(primes)
    factors = [f for w in sub_wheels for f in w]
    n_wheel_primes = len(factors) - 1  # the odd ones
    climb_squares = sorted(  # squares of the primes involved in climbing
        [4] + [9 for p, e in factors if (p, e) == (3, 2)],
        reverse=True,
    )
    wheel_modulus = int(tables["wheel_modulus"])
    lifts = [
        tables[f"lifted_suspicious_residues_{i}"].tolist()
        for i in range(len(sub_wheels))
    ]

    root_type = c_uint_type(max_prime - 1)
    roots_rows, n_roots_rows = [], []
    for p in primes:
        roots = square_roots_mod(p)
        padded = roots + [[]] * (max_prime - len(roots))
        pairs = ("{" + c_array([*r, 0, 0][:2]) + "}" for r in padded)
        roots_rows.append("{" + c_array(pairs) + "}")
        n_roots_rows.append("{" + c_array(len(r) for r in padded) + "}")
    roots_body = c_array(roots_rows)
    n_roots_body = c_array(n_roots_rows)

    sieve_rows = [
        "{"
        + c_array(
            "{" + c_array(f"UINT64_C(0x{int(w):016x})" for w in mask) + "}"
            for mask in row
        )
        + "}"
        for row in tables["sieve_masks"]
    ]
    sieve_body = c_array(sieve_rows)

    climb_body = c_array(climb_squares)

    sub_wheel_defs = []
    for i, ls in enumerate(lifts):
        sub_wheel_defs.append(
            f"#define WHEEL_SIZE_{i} {len(ls)}\n"
            f"static const uint64_t "
            f"LIFTED_SUSPICIOUS_RESIDUES_{i}[WHEEL_SIZE_{i}] = "
            f"{{{c_array(ls)}}};"
        )
    sub_wheel_body = "\n".join(sub_wheel_defs)

    return f"""/*
 * Generated by make_tables.py, do not edit.
 *
 * Well I can't force you to leave this file alone, but your changes will be
 * overwritten next time you run make_tables.py.
 */

#ifndef TABLES_H
#define TABLES_H

#include <stdint.h>

#define N_PRIMES {len(primes)}
#define MAX_PRIME {max_prime}
static const int PRIMES[N_PRIMES] = {{{c_array(primes)}}};

static const {root_type} ROOTS[N_PRIMES][MAX_PRIME][2] = {{{roots_body}}};
static const uint8_t N_ROOTS[N_PRIMES][MAX_PRIME] = {{{n_roots_body}}};

#define N_WHEEL_PRIMES {n_wheel_primes}
#define WHEEL_MODULUS UINT64_C({wheel_modulus})
#define N_SUB_WHEELS {len(sub_wheels)}
{sub_wheel_body}

#define BLOCK_N_PERIODS {int(tables["block_n_periods"])}
#define BLOCK_SIZE ((unsigned __int128)BLOCK_N_PERIODS * WHEEL_MODULUS)
// The last block that ends at or below D_MAX, defined in forms.h
#define BLOCK_INDEX_MAX ((uint64_t)((D_MAX + 1) / BLOCK_SIZE - 1))
#define N_SIEVE_PRIMES (N_PRIMES - N_WHEEL_PRIMES)
// Each mask is BLOCK_N_PERIODS bits, in 64-bit words, the low ones first
#define N_MASK_WORDS (BLOCK_N_PERIODS / 64)
static const uint64_t SIEVE_MASKS[N_SIEVE_PRIMES][MAX_PRIME][N_MASK_WORDS] =
    {{{sieve_body}}};

#define N_CLIMB_SQUARES {len(climb_squares)}
static const uint64_t CLIMB_SQUARES[N_CLIMB_SQUARES] = {{{climb_body}}};

#define LARGE_D_MIN ((uint64_t)4 * MAX_PRIME * MAX_PRIME + 1)
#endif
"""


def make_tables(
    primes: list[int],
    sub_wheels: list[list[tuple[int, int]]],
    n_periods: int = BLOCK_N_PERIODS,
) -> dict[str, np.ndarray]:
    r"""Return the tables of the wheels and the sieve, for `tables.npz`.

    Args:
        primes: The odd primes $p$ for the $\mathbf{A_p}$ tests, in increasing
            order.
        sub_wheels: The factors of the sub-wheel moduli, from outermost to
            innermost, as in `SUB_WHEELS`.
        n_periods: The number of periods of the wheel in a block, a multiple
            of $128$.

    Returns:
        A dict containing:

        - `wheel_modulus` (`uint64`): the product of all prime-exponent pairs
          in `SUB_WHEELS`, corresponds to `WHEEL_MODULUS` in `tables.h`.
        - `block_n_periods` (`uint64`): `n_periods`, the number of
          periods of the wheel in a block, as in `tables.h`.
        - `lifted_suspicious_residues_i` (`(n_i,)`, `uint64`, where $n_i$ is
          the size of sub-wheel $i$): the lifts of its suspicious residues
          to residues mod `wheel_modulus`, see `lift_residues`. Corresponds to
          `LIFTED_SUSPICIOUS_RESIDUES_i` in `tables.h`.
        - `sieve_primes` (`(N_SIEVE_PRIMES,)`, where `N_SIEVE_PRIMES` is the
          number of primes in `PRIMES` not used in the `SUB_WHEELS`): the sieve
          primes, corresponds to `PRIMES[N_WHEEL_PRIMES ..]` in `tables.h`.
        - `sieve_masks`: binary masks, corresponding to
          `SIEVE_MASKS[N_SIEVE_PRIMES][MAX_PRIME][N_MASK_WORDS]` in
          `tables.h`. Has shape `(N_SIEVE_PRIMES, MAX_PRIME, n_periods / 64)`.
          Row $j$ is `sieve_masks(p_j, wheel_modulus, n_periods)`, each mask
          split into $64$-bit words, the low ones first.

    """
    wheels = [wheel(factors) for factors in sub_wheels]
    moduli = [m for m, _ in wheels]
    wheel_modulus = prod(moduli)
    lifts = lift_residues(moduli, [k for _, k in wheels])
    n_wheel_primes = sum(len(w) for w in sub_wheels) - 1  # the odd ones
    sieve_primes = primes[n_wheel_primes:]
    masks = np.array(
        [
            [
                [(m >> (64 * w)) & (2**64 - 1) for w in range(n_periods // 64)]
                for m in sieve_masks(p, wheel_modulus, n_periods, max(primes))
            ]
            for p in sieve_primes
        ],
        dtype=np.uint64,
    )
    tables = {
        "wheel_modulus": np.uint64(wheel_modulus),
        "block_n_periods": np.uint64(n_periods),
        "sieve_primes": np.array(sieve_primes, dtype=np.int64),
        "sieve_masks": masks,
    }
    for i, ls in enumerate(lifts):
        tables[f"lifted_suspicious_residues_{i}"] = np.array(
            ls, dtype=np.uint64
        )
    return tables


@click.command()
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default="tables.h",
    help="Generated header (default: tables.h)",
)
@click.option(
    "--npz",
    type=click.Path(dir_okay=False, path_type=Path),
    default="tables.npz",
    help="Generated tables of the wheels and the sieve (default: tables.npz)",
)
@click.option(
    "--block-n-periods",
    type=int,
    default=BLOCK_N_PERIODS,
    help=f"Periods of the wheel per block (default: {BLOCK_N_PERIODS})",
)
def main(output: Path, npz: Path, block_n_periods: int) -> None:
    """Generate tables.h and tables.npz for ODD_PRIMES and SUB_WHEELS."""
    if block_n_periods <= 0 or block_n_periods % 128 != 0:
        raise click.BadParameter("must be a positive multiple of 128")
    primes = sorted(ODD_PRIMES)
    validate_wheel(primes, SUB_WHEELS)
    t = make_tables(primes, SUB_WHEELS, block_n_periods)
    np.savez(npz, allow_pickle=False, **t)
    output.write_text(header(primes, SUB_WHEELS, t))


if __name__ == "__main__":
    main()
