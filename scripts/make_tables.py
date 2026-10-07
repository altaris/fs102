"""Generate tables.h, the precomputed constant tables used by the C worker."""

from collections.abc import Iterable
from math import prod
from pathlib import Path

import click

# The type P checks use the odd primes up to MAX_PRIME
MAX_PRIME = 251

# The wheels, from outermost to innermost, as lists of factors p^e given as
# (p, e): 2^4 for the prime 2, and p or p^2 for an odd prime p. A square p^2
# also rules out the type Cp values, d = 0 mod p^2, which the worker recovers
# by climbing. Their moduli multiply to the size of the combined wheel, and the
# innermost list (here 13 * 31 * 37 * 41, 44688 residues, about 350 kB) is
# meant to stay in L2 cache.
WHEELS = [
    [(2, 4), (3, 2), (7, 1), (11, 1), (19, 1)],
    [(5, 1), (17, 1), (23, 1), (29, 1)],
    [(13, 1), (31, 1), (37, 1), (41, 1)],
]


def odd_primes(bound: int) -> list[int]:
    """Return the odd primes up to bound, in increasing order."""
    return [
        n
        for n in range(3, bound + 1, 2)
        if all(n % k for k in range(3, int(n**0.5) + 1, 2))
    ]


def nonzero_squares(modulus: int) -> set[int]:
    """Return the nonzero squares mod modulus."""
    return {x * x % modulus for x in range(1, modulus)} - {0}


def square_roots(p: int) -> list[list[int]]:
    """Return the square roots of -r mod p, for each r in [0, p).

    The r-th list holds the b in [0, p) with b^2 + r = 0 mod p, in increasing
    order: [0] for r = 0, two roots if -r is a nonzero square, none otherwise.
    """
    roots: list[list[int]] = [[] for _ in range(p)]
    for b in range(p):
        roots[-b * b % p].append(b)
    return roots


def factor_residues(p: int, e: int) -> list[int]:
    """Return the residues mod the wheel factor p^e that it keeps.

    These are the residues r such that the factor does not rule out the
    d = r mod p^e, i.e.:
    - for 2^4, r = 0, 3 mod 4 (valid discriminant), but r not 0, 12 mod 16
      (type C2: r / 4 is a discriminant) nor 7 mod 8 (type P at 2, see
      has_type_p_witness() in forms.c), i.e. r in {3, 4, 8, 11};
    - for p or p^2, -r a zero or non-square mod p, and for p^2, r not 0 mod
      p^2 (type Cp: r / p^2 is a discriminant).
    """
    if p == 2:
        return [3, 4, 8, 11]
    squares = nonzero_squares(p)
    kept = [r for r in range(p**e) if -r % p not in squares]
    if e == 2:
        kept.remove(0)
    return kept


def wheel_residues(wheel: list[tuple[int, int]]) -> tuple[int, list[int]]:
    """Return the modulus of a wheel and its sorted kept residues.

    The modulus is the product of the factors of the wheel, and the kept
    residues are those that each factor keeps, combined with the
    Chinese remainder theorem one factor at a time.
    """
    modulus, residues = 1, [0]
    for p, e in wheel:
        m, kept = p**e, factor_residues(p, e)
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
    """
    moduli_residues = [wheel_residues(w) for w in wheels]
    size = prod(m for m, _ in moduli_residues)
    terms = []
    for m, residues in moduli_residues:
        rest = size // m
        e = rest * pow(rest, -1, m)
        terms.append([r * e % size for r in residues])
    return size, terms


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


def header(primes: list[int], wheels: list[list[tuple[int, int]]]) -> str:
    """Return the contents of tables.h, for wheels from outermost to innermost.

    The odd primes of the wheels must be the smallest ones of primes, since
    the worker checks the others, PRIMES[WHEEL_PRIMES ..], one d at a time.
    """
    max_prime = max(primes)
    factors = [f for w in wheels for f in w]
    for p, e in factors:
        if (p, e) != (2, 4) and (p == 2 or e not in (1, 2)):
            msg = f"Wheel factor {p}^{e} is not 2^4, nor p or p^2 for odd p"
            raise click.ClickException(msg)
    wheel_primes = sorted(p for p, _ in factors)
    n_wheel_primes = len(wheel_primes) - 1  # the odd ones
    if wheel_primes != [2, *primes[:n_wheel_primes]]:
        msg = (
            "The wheels must hold 2 and the smallest odd primes, each once, "
            f"not the primes {wheel_primes}"
        )
        raise click.ClickException(msg)
    # The squares the worker climbs by: 4 (type C2), and the p^2 of the wheels
    climb_squares = sorted(
        [4] + [p * p for p, e in factors if p != 2 and e == 2],
        reverse=True,
    )
    wheel_size, terms = wheel_terms(wheels)
    # The worker adds a term to a partial sum < WHEEL_SIZE before reducing it
    if 2 * wheel_size >= 2**64:
        msg = f"Wheel size {wheel_size} is too large for 64 bits"
        raise click.ClickException(msg)
    root_type = c_uint_type(max_prime - 1)

    # One row per prime, padded up to MAX_PRIME with empty root lists
    roots_rows = []
    num_roots_rows = []
    for p in primes:
        roots = square_roots(p)
        padded = roots + [[]] * (max_prime - len(roots))
        pairs = ("{" + c_array([*r, 0, 0][:2]) + "}" for r in padded)
        roots_rows.append("{" + c_array(pairs) + "}")
        num_roots_rows.append("{" + c_array(len(r) for r in padded) + "}")
    roots_body = c_array(roots_rows)
    num_roots_body = c_array(num_roots_rows)

    climb_body = c_array(climb_squares)
    num_tuples = prod(len(ts) for ts in terms)
    kept_percent = 100 * num_tuples / wheel_size
    wheel_defs = []
    for i, (w, ts) in enumerate(zip(wheels, terms, strict=True)):
        moduli = " * ".join(str(p**e) for p, e in w)
        wheel_defs.append(
            f"/* Wheel {i}: {moduli} */\n"
            f"#define NUM_WHEEL_TERMS_{i} {len(ts)}\n"
            f"static const uint64_t WHEEL_TERMS_{i}[NUM_WHEEL_TERMS_{i}] = "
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
 * Wheels, from outermost to innermost, over 16 and the WHEEL_PRIMES smallest
 * odd primes p, as factors p or p^2, with pairwise coprime moduli. Their
 * product is WHEEL_SIZE, a wheel that is never stored: its kept residues are
 * the k in [0, WHEEL_SIZE) with k = 0, 3 mod 4, k not 0, 12 mod 16 (type C2),
 * k not 7 mod 8 (type P at 2), -k a zero or non-square mod each wheel prime,
 * and k not 0 mod each p^2 factor (type Cp)
 * ({kept_percent:.3f}% of d kept, {num_tuples} residues). By the Chinese
 * remainder theorem, they are the sums WHEEL_TERMS_0[i_0] + WHEEL_TERMS_1[i_1]
 * + ... mod WHEEL_SIZE, over all the tuples (i_0, i_1, ...): each wheel term
 * is a kept residue r of that wheel, times the e = 1 mod its modulus and 0 mod
 * the others. The sums are not in increasing order.
 */
#define WHEEL_PRIMES {n_wheel_primes}
#define WHEEL_SIZE UINT64_C({wheel_size})
#define NUM_WHEELS {len(wheels)}
{wheels_body}

/**
 * The squares q^2 of the types Cq the wheels rule out, in decreasing order: 4
 * for type C2 (d = 0, 12 mod 16), and the squares among the wheel factors.
 * They are the values climb_chains() climbs by, see worker.c.
 */
#define NUM_CLIMB_SQUARES {len(climb_squares)}
static const uint64_t CLIMB_SQUARES[NUM_CLIMB_SQUARES] = {{{climb_body}}};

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
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default="tables.h",
    help="Generated header (default: tables.h)",
)
def main(output: Path) -> None:
    """Generate the tables for the odd primes up to MAX_PRIME."""
    output.write_text(header(odd_primes(MAX_PRIME), WHEELS))


if __name__ == "__main__":
    main()
