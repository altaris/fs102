"""Generate the precomputed constant tables of the worker.

They come in two files, generated together so that they always agree:
tables.h for the C side, and tables.npz for the GPU sieve of worker.py.
"""

from collections.abc import Iterable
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
"""
Primes for P-tests, not necessarily consecutive but in increasing order.
"""

WHEELS = [
    [(37, 1), (41, 1), (43, 1)],
    [(2, 4), (3, 2), (7, 1), (11, 1)],
    [(5, 1), (13, 1), (17, 1)],
    [(19, 1), (23, 1), (29, 1), (31, 1)],
]
"""
The 4 wheels, described as a list of (prime, multiplicity) pairs. For example,
`[(2, 4), (3, 2), (7, 1), (11, 1)]` is the wheel size $2^4 \times 3^2 \times 7
\times 11 = 11088$.
"""

BLOCK_N_PERIODS = 64
"""
Number of wheel periods in an output block. Thus, a block covers all
discriminants in $[N \times 64 W, (N + 1) \times 64 W - 1]$, where $N$ is the
block index. This also defines the number of bits in the sieving masks, see
`sieve_masks`.
"""


def nonzero_squares(m: int) -> set[int]:
    """Return the set of nonzero squares modulo `m`.

    Args:
        m: The modulus, at least 2.

    Examples:
        >>> nonzero_squares(7)
        {1, 2, 4}

        Modulo 9, $3^2 = 6^2 = 0$, and so they are left out:

        >>> nonzero_squares(9)
        {1, 4, 7}

    """
    return {x * x % m for x in range(1, m)} - {0}


def square_roots(m: int) -> list[list[int]]:
    """Return the square roots of $-r$ mod $m$, for each $r$ in $[0, m)$.

    Args:
        m: An odd prime.

    Returns:
        A list whose r-th element is the list of the $b$ 's in $[0, m)$ with
        $b^2 + r = 0$ mod $m$, in increasing order. If $r = 0$, the
        corresponding entry is simply `[0]`. If $-r$ is not a square, the
        corresponding entry is an empty list.

    Examples:
        Modulo $5$, we have $1 = 1^2 = 4^2$ and $4 = 2^2 = 3^2$, whereas
        $2$ and $3$ are not squares. Thus,

        >>> square_roots(5)
        [[0], [2, 3], [], [], [1, 4]]

    """
    roots: list[list[int]] = [[] for _ in range(m)]
    for b in range(m):
        roots[-b * b % m].append(b)
    return roots


def suspicious_residues_pe(p: int, e: int) -> list[int]:
    r"""Return the "suspicious" discriminant residues mod $p^e$.

    A suspicious discriminant residue mod $p^e$ is one that a large $D$
    (at least LARGE_D_MIN) can have without being ruled out as non-FS by type
    $\mathbf{A_p}$, nor by type $\mathbf{F_p}$ ($\mathbf{F_2}$, $\mathbf{F_3}$,
    or $\mathbf{F_+}$ for $p \geq 5$). The smaller $D$ are all checked by
    `scan_small` in `worker.c` instead. The suspicious residues $r$ are:

    - For $2^4$,
        - $r = 0$ or $3$ mod $4$ (valid discriminant),
        - ... but $r$ not $0$ or $12$ mod $16$ (type $\mathbf{F_2}$)
        - ... nor $7$ mod $8$ (type $\mathbf{A_2}$, see `has_type_a_witness` in
          `forms.c`)
        so what's left is $\{ 3, 4, 8, 11 \}$;
    - For $p^1$ or $p^2$ with $p$ odd, $-r$ is zero or a non-square mod $p$
      (otherwise type $\mathbf{A_p}$, since $c > p$ for large $D$);
    - For $p^2$, also $r$ not $0$ mod $p^2$: for $p = 3$, type $\mathbf{F_3}$,
      not FS if $D / 9$ is not, which the worker settles by climbing (see
      `CLIMB_SQUARES`); for $p \geq 5$, never FS once $D > 4 p^4$, since
      $(p^2, p m, (m^2 + D / p^2) / 4)$ is then a witness for a suitable $m$
      (see the type $\mathbf{F_+}$ lemma of the paper), so no climbing.

    Real sus if you ask me.

    Args:
        p: a prime.
        e: Must be $4$ for $p = 2$, otherwise $1$ or $2$.

    Returns:
        The kept residues, in increasing order.

    Examples:
        >>> suspicious_residues_pe(2, 4)
        [3, 4, 8, 11]

        Modulo $5$, $-1 = 4$ and $-4 = 1$ are nonzero squares, so $1$ and $4$
        are excluded:

        >>> suspicious_residues_pe(5, 1)
        [0, 2, 3]

        Modulo $3$, $-2 = 1$ is a nonzero square, so $p = 3$ excludes $\{ 2, 5,
        8 \}$ mod $9$, and $9$ also excludes $0$ (type $\mathbf{F_3}$):

        >>> suspicious_residues_pe(3, 2)
        [1, 3, 4, 6, 7]

    """
    if p == 2:
        return [3, 4, 8, 11]
    sus_af = [r for r in range(p**e) if -r % p not in nonzero_squares(p)]
    if e == 2:
        sus_af.remove(0)
    return sus_af


def suspicious_residues_w(
    wheel: list[tuple[int, int]],
) -> tuple[int, list[int]]:
    """Return the "suspicious" discriminant residues mod the wheel.

    The modulus is the product of the factors of the wheel, and the kept
    residues are those that each factor keeps (see suspicious_residues_pe()),
    combined with the Chinese remainder theorem one factor at a time.

    Args:
        wheel: The factors of the wheel, as (p, e) pairs for p^e, see
            suspicious_residues_pe(). Their primes are distinct.

    Returns:
        The modulus M, and the residues r mod M that each factor p^e keeps,
        i.e. such that r mod p^e is in suspicious_residues_pe(p, e), in
        increasing
        order.

    Examples:
        3 keeps 0 and 1 mod 3, and 5 keeps 0, 2 and 3 mod 5, so the wheel
        3 * 5 keeps the 2 * 3 residues mod 15 with these residues, e.g.
        13 = 1 mod 3 and 13 = 3 mod 5:

        >>> suspicious_residues_w([(3, 1), (5, 1)])
        (15, [0, 3, 7, 10, 12, 13])

    """
    modulus, residues = 1, [0]
    for p, e in wheel:
        m, kept = p**e, suspicious_residues_pe(p, e)
        # The x mod modulus * m with x = r mod modulus and x = s mod m
        inverse = pow(modulus, -1, m)
        residues = [
            r + modulus * ((s - r) * inverse % m)
            for r in residues
            for s in kept
        ]
        modulus *= m
    return modulus, sorted(residues)


def wheel_terms(
    wheels: list[list[tuple[int, int]]],
) -> tuple[int, list[list[int]]]:
    """Return the size of the combined wheel, and the terms of each wheel.

    The combined wheel has size W, the product of the moduli M_i of the wheels,
    which are pairwise coprime. By the Chinese remainder theorem, its kept
    residues are the r = sum of the r_i e_i mod W, over all the tuples of kept
    residues r_i mod M_i, where e_i = 1 mod M_i and e_i = 0 mod W / M_i. The
    terms of wheel i are the r_i e_i mod W.

    Args:
        wheels: The wheels, from outermost to innermost, each a list of (p, e)
            factors as in suspicious_residues_w(). Their primes are distinct.

    Returns:
        The size W, and for each wheel, its terms r_i e_i mod W, in the order
        of the kept residues r_i of suspicious_residues_w().

    Examples:
        For the wheels 16 and 5, W = 80, e_0 = 65 (= 1 mod 16, 0 mod 5) and
        e_1 = 16 (= 0 mod 16, 1 mod 5). The residues 3, 4, 8, 11 mod 16 give
        the terms 3 * 65 = 35, 20, 40, 75 mod 80, and 0, 2, 3 mod 5 give 0, 32,
        48:

        >>> wheel_terms([[(2, 4)], [(5, 1)]])
        (80, [[35, 20, 40, 75], [0, 32, 48]])

        A sum of terms can exceed W, which is why it is reduced mod W: the
        terms of 11 mod 16 and 3 mod 5 give 75 + 48 = 123 = 43 mod 80, and
        indeed 43 = 11 mod 16 and 43 = 3 mod 5.

    """
    moduli_residues = [suspicious_residues_w(w) for w in wheels]
    size = prod(m for m, _ in moduli_residues)
    terms = []
    for m, residues in moduli_residues:
        rest = size // m
        e = rest * pow(rest, -1, m)
        terms.append([r * e % size for r in residues])
    return size, terms


def sieve_masks(p: int, wheel_size: int) -> list[int]:
    """Return the masks of the sieve at the odd prime p.

    The worker sieves the candidates d + k W at once, for k in
    [0, BLOCK_N_PERIODS), with W = wheel_size and d a residue of the combined
    wheel: bit k of a word stands for d + k W. Whether p rules out d + k W,
    i.e. whether -(d + k W) is a nonzero square mod p, only depends on
    i = d mod p and k, so it is tabulated as one mask per i: ANDing the word
    with the mask of d mod p clears the bits of the candidates that p rules
    out.

    Args:
        p: An odd prime, not dividing wheel_size.
        wheel_size: The size W of the combined wheel.

    Returns:
        The BLOCK_N_PERIODS-bit masks, for i in [0, p): bit k of the i-th one
        is set iff -(i + k W) is not a nonzero square mod p.

    Examples:
        Modulo 5, -1 = 4 and -4 = 1 are the nonzero squares, so 5 rules out the
        d = 1, 4 mod 5. With W = 16 = 1 mod 5, the candidates of d = 0 mod 5
        are k mod 5, so 5 rules out k = 1, 4, 6, 9, ...: the lowest 10 bits of
        the mask, from k = 9 down to k = 0, are

        >>> f"{sieve_masks(5, 16)[0] & 0x3FF:010b}"
        '0110101101'

    """
    squares = nonzero_squares(p)
    return [
        sum(
            1 << k
            for k in range(BLOCK_N_PERIODS)
            if -(i + k * wheel_size) % p not in squares
        )
        for i in range(p)
    ]


def c_uint_type(max_value: int) -> str:
    """Return the smallest C unsigned integer type holding max_value.

    Args:
        max_value: The largest value the type must hold.

    Returns:
        uint8_t, uint16_t, uint32_t or uint64_t.

    Raises:
        ValueError: If max_value does not fit in 64 bits.

    """
    for bits in (8, 16, 32, 64):
        if max_value < 2**bits:
            return f"uint{bits}_t"
    msg = f"{max_value} does not fit in 64 bits"
    raise ValueError(msg)


def c_array(values: Iterable[object]) -> str:
    """Format values as the body of a C array initializer, on one line.

    Args:
        values: The elements, formatted with str().

    Returns:
        The elements, separated by commas.

    """
    return ", ".join(map(str, values))


def header(
    primes: list[int],
    wheels: list[list[tuple[int, int]]],
    tables: dict[str, np.ndarray],
) -> str:
    """Return the contents of tables.h.

    Args:
        primes: The odd primes of the type A checks, in increasing order.
        wheels: The wheels, from outermost to innermost, as in wheel_terms().
            Their odd primes must be the smallest ones of primes, since the
            worker checks the others, PRIMES[N_WHEEL_PRIMES ..], one d at a
            time.
        tables: The tables of primes and wheels, see npz_tables(): tables.h
            holds them too, with the tables of the C half only.

    Returns:
        The C header, see the comments in it.

    Raises:
        click.ClickException: If a wheel factor is not 2^4, p or p^2 for an
            odd prime p, with 4 p^4 < LARGE_D_MIN for p^2 and p >= 5, if the
            wheel primes are not 2 and the smallest of primes, each once, or if
            the wheel size is too large for the 64-bit arithmetic of the
            worker.

    """
    max_prime = max(primes)
    factors = [f for w in wheels for f in w]
    for p, e in factors:
        if (p, e) != (2, 4) and (p == 2 or e not in (1, 2)):
            msg = f"Wheel factor {p}^{e} is not 2^4, nor p or p^2 for odd p"
            raise click.ClickException(msg)
        # Type F_+ (p^2, p >= 5) needs D > 4 p^4 for its witness: LARGE_D_MIN
        if p >= 5 and e == 2 and 4 * p**4 >= 4 * max_prime**2 + 1:
            msg = f"Wheel factor {p}^2 needs 4 * {p}^4 below LARGE_D_MIN"
            raise click.ClickException(msg)
    wheel_primes = sorted(p for p, _ in factors)
    n_wheel_primes = len(wheel_primes) - 1  # the odd ones
    if wheel_primes != [2, *primes[:n_wheel_primes]]:
        msg = (
            "The wheels must hold 2 and the smallest odd primes, each once, "
            f"not the primes {wheel_primes}"
        )
        raise click.ClickException(msg)
    # The squares the worker climbs by: 4 (type F_2), and 9 (type F_3) if 3^2
    # is a wheel factor. A type F_+ value (p >= 5) is never FS: no climbing
    climb_squares = sorted(
        [4] + [9 for p, e in factors if (p, e) == (3, 2)],
        reverse=True,
    )
    wheel_size = int(tables["wheel_size"])
    terms = [tables[f"wheel_terms_{i}"].tolist() for i in range(len(wheels))]
    # The sums of wheel terms are reduced mod wheel_size from below
    # 2 wheel_size, in 64 bits; BLOCK_SIZE is 128 bits, so it can exceed 2^64
    if 2 * wheel_size >= 2**64:
        msg = f"Wheel size {wheel_size} is too large for 64 bits"
        raise click.ClickException(msg)
    # In block 0, only the k = 0 candidates can be below LARGE_D_MIN
    if wheel_size <= 4 * max_prime**2 + 1:
        msg = f"Wheel size {wheel_size} must be above LARGE_D_MIN"
        raise click.ClickException(msg)
    root_type = c_uint_type(max_prime - 1)

    # One row per prime, padded up to MAX_PRIME with empty root lists
    roots_rows = []
    n_roots_rows = []
    for p in primes:
        roots = square_roots(p)
        padded = roots + [[]] * (max_prime - len(roots))
        pairs = ("{" + c_array([*r, 0, 0][:2]) + "}" for r in padded)
        roots_rows.append("{" + c_array(pairs) + "}")
        n_roots_rows.append("{" + c_array(len(r) for r in padded) + "}")
    roots_body = c_array(roots_rows)
    n_roots_body = c_array(n_roots_rows)

    # One row per sieve prime (the primes after the wheel primes), padded up to
    # MAX_PRIME with empty masks
    sieve_rows = [
        "{" + c_array(f"UINT64_C(0x{int(m):016x})" for m in row) + "}"
        for row in tables["sieve_masks"]
    ]
    sieve_body = c_array(sieve_rows)

    climb_body = c_array(climb_squares)
    n_tuples = prod(len(ts) for ts in terms)
    kept_percent = 100 * n_tuples / wheel_size
    wheel_defs = []
    for i, (w, ts) in enumerate(zip(wheels, terms, strict=True)):
        moduli = " * ".join(str(p**e) for p, e in w)
        wheel_defs.append(
            f"/* Wheel {i}: {moduli} */\n"
            f"#define N_WHEEL_TERMS_{i} {len(ts)}\n"
            f"static const uint64_t WHEEL_TERMS_{i}[N_WHEEL_TERMS_{i}] = "
            f"{{{c_array(ts)}}};"
        )
    wheels_body = "\n".join(wheel_defs)
    return f"""\
/*
 * Generated by make_tables.py, do not edit.
 */

#ifndef TABLES_H
#define TABLES_H

#include <stdint.h>

/**
 * The N_PRIMES primes of the type A checks, in increasing order.
 */
#define N_PRIMES {len(primes)}
#define MAX_PRIME {max_prime}
static const int PRIMES[N_PRIMES] = {{{c_array(primes)}}};

/**
 * Square roots of -r modulo PRIMES[i]:
 * ROOTS[i][r][0 .. N_ROOTS[i][r] - 1] are the b in [0, p) with
 * b^2 + r = 0 mod p, in increasing order. An odd prime has at most 2.
 */
static const {root_type} ROOTS[N_PRIMES][MAX_PRIME][2] = {{{roots_body}}};
static const uint8_t N_ROOTS[N_PRIMES][MAX_PRIME] = {{{n_roots_body}}};

/**
 * Wheels, from outermost to innermost, over 16 and the N_WHEEL_PRIMES smallest
 * odd primes p, as factors p or p^2, with pairwise coprime moduli. Their
 * product is WHEEL_SIZE, a wheel that is never stored: its kept residues are
 * the k in [0, WHEEL_SIZE) with k = 0, 3 mod 4, k not 0, 12 mod 16 (type F_2),
 * k not 7 mod 8 (type A_2), -k a zero or non-square mod each wheel prime,
 * and k not 0 mod each p^2 factor (type F_p, F_+ for p >= 5: never FS above
 * 4 p^4)
 * ({kept_percent:.3f}% of d kept, {n_tuples} residues). By the Chinese
 * remainder theorem, they are the sums WHEEL_TERMS_0[i_0] + WHEEL_TERMS_1[i_1]
 * + ... mod WHEEL_SIZE, over all the tuples (i_0, i_1, ...): each wheel term
 * is a kept residue r of that wheel, times the e = 1 mod its modulus and 0 mod
 * the others. The sums are not in increasing order.
 */
#define N_WHEEL_PRIMES {n_wheel_primes}
#define WHEEL_SIZE UINT64_C({wheel_size})
#define N_WHEELS {len(wheels)}
{wheels_body}

/**
 * The worker goes through the d by blocks of BLOCK_SIZE = BLOCK_N_PERIODS
 * WHEEL_SIZE, with BLOCK_N_PERIODS = 64, a 128-bit value: for
 * each residue d of the combined wheel, it sieves the 64 candidates
 * d + k WHEEL_SIZE of a block at once, with bit k of a 64-bit word for the
 * k-th one. For the sieve primes, PRIMES[N_WHEEL_PRIMES ..], bit k of
 * SIEVE_MASKS[j][i] is set iff -(i + k WHEEL_SIZE) is not a nonzero square
 * mod p = PRIMES[N_WHEEL_PRIMES + j], for i in [0, p): ANDing the word with
 * SIEVE_MASKS[j][d % p] clears the bits of the candidates p rules out (type
 * A_p, for d >= LARGE_D_MIN).
 */
#define BLOCK_N_PERIODS {BLOCK_N_PERIODS}
#define BLOCK_SIZE ((unsigned __int128)BLOCK_N_PERIODS * WHEEL_SIZE)
#define N_SIEVE_PRIMES (N_PRIMES - N_WHEEL_PRIMES)
static const uint64_t SIEVE_MASKS[N_SIEVE_PRIMES][MAX_PRIME] =
    {{{sieve_body}}};

/**
 * The squares q^2 of the types F_q the wheels rule out, in decreasing order: 4
 * for type F_2 (d = 0, 12 mod 16), and the squares among the wheel factors.
 * They are the values climb_chains() climbs by, see worker.c.
 */
#define N_CLIMB_SQUARES {len(climb_squares)}
static const uint64_t CLIMB_SQUARES[N_CLIMB_SQUARES] = {{{climb_body}}};

/**
 * For d > 4p^2, the type A_p check reduces to "is -d a nonzero square
 * mod p": with b a root, parity-matched to d, the form (p, b, (b^2 + d) / 4p)
 * has c > p since d > 4p^2, so it is a witness iff 0 < |b| < p, i.e. iff p
 * does not divide d (otherwise b = 0 or |b| = p). Above LARGE_D_MIN this holds
 * for all PRIMES.
 */
#define LARGE_D_MIN ((uint64_t)4 * MAX_PRIME * MAX_PRIME + 1)
#endif
"""


def npz_tables(
    primes: list[int], wheels: list[list[tuple[int, int]]]
) -> dict[str, np.ndarray]:
    """Return the tables of the GPU sieve of worker.py, for tables.npz.

    tables.h holds them too, see header(), which also validates the
    arguments.

    Args:
        primes: The odd primes of the type A checks, in increasing order.
        wheels: The wheels, from outermost to innermost, as in wheel_terms().

    Returns:
        The arrays, by name:

        - wheel_size: WHEEL_SIZE;
        - wheel_terms_i: WHEEL_TERMS_i, for each wheel i;
        - sieve_primes: the sieve primes, PRIMES[N_WHEEL_PRIMES ..];
        - sieve_masks: SIEVE_MASKS, one row per sieve prime, padded up to
          MAX_PRIME with empty masks.

    """
    wheel_size, terms = wheel_terms(wheels)
    n_wheel_primes = sum(len(w) for w in wheels) - 1  # the odd ones
    sieve_primes = primes[n_wheel_primes:]
    masks = np.zeros((len(sieve_primes), max(primes)), dtype=np.uint64)
    for j, p in enumerate(sieve_primes):
        masks[j, :p] = sieve_masks(p, wheel_size)
    tables = {
        "wheel_size": np.uint64(wheel_size),
        "sieve_primes": np.array(sieve_primes, dtype=np.int64),
        "sieve_masks": masks,
    }
    for i, ts in enumerate(terms):
        tables[f"wheel_terms_{i}"] = np.array(ts, dtype=np.uint64)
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
    help="Generated tables of the GPU sieve (default: tables.npz)",
)
def main(output: Path, npz: Path) -> None:
    """Generate the tables for ODD_PRIMES."""
    tables = npz_tables(ODD_PRIMES, WHEELS)
    np.savez(npz, allow_pickle=False, **tables)
    output.write_text(header(ODD_PRIMES, WHEELS, tables))


if __name__ == "__main__":
    main()
