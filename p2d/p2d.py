r"""Check $D = p^2 D_0$, for the known FSDs $D_0$ and the primes $p \leq 7$.

Each line of the output file is one of

- `D_0 p D known_fsd` if $D$ is one of the known FSDs,
- `D_0 p D a b c` if $a x^2 + b x y + c y^2$ is a witness of $D$, found by
  exhaustive search,
- `D_0 p D new_fsd` if $D$ is a new FSD.
"""

from itertools import product
from math import gcd
from pathlib import Path

import click

KNOWN_FSDS: list[int] = [
    3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 24, 27, 28, 32, 35, 36, 40, 43, 48, 51,
    52, 60, 64, 67, 72, 75, 84, 88, 91, 96, 99, 100, 112, 115, 120, 123, 132,
    147, 148, 160, 163, 168, 180, 187, 192, 195, 228, 232, 235, 240, 267, 280,
    288, 312, 315, 340, 352, 372, 403, 408, 420, 427, 435, 448, 480, 483, 520,
    532, 555, 595, 627, 660, 672, 708, 715, 760, 795, 840, 928, 960, 1012,
    1092, 1120, 1155, 1248, 1320, 1380, 1428, 1435, 1540, 1632, 1848, 1995,
    2080, 3003, 3040, 3315, 3360, 5280, 5460, 7392,
]  # fmt: skip
r"""The 101 known FSDs $D$ (i.e. the FS discriminants $\Delta = -D$)."""

PRIMES: list[int] = [2, 3, 5, 7]
r"""The primes $p$ of $D = p^2 D_0$."""


def witness(d: int) -> tuple[int, int, int] | None:
    r"""Return a witness of $D$, by exhaustive search.

    As `has_type_e_witness` in `exhaustive/forms.c`: the first $(a, b, c)$ with
    $2 \leq a$, $3 a^2 < D$ (so $a$ is the smallest coefficient of a reduced
    form), $0 < b < a < c$, $b^2 + D = 4 a c$ and $\gcd(a, b, c) = 1$, in
    increasing order of $a$, then $b$.

    Args:
        d: A discriminant magnitude $D$, i.e. $0$ or $3$ mod $4$.

    Returns:
        The witness $(a, b, c)$, or `None` if $D$ is FS.

    Examples:
        >>> witness(4 * 3) is None  # 12 is FS
        True
        >>> witness(9 * 7)  # 7 mod 8, so type A_2
        (2, 1, 8)

    """
    a = 2
    while 3 * a * a < d:
        for b in range(1, a):
            c, r = divmod(b * b + d, 4 * a)
            if r == 0 and c > a and gcd(a, b, c) == 1:
                return a, b, c
        a += 1
    return None


@click.command()
@click.argument(
    "output",
    type=click.Path(dir_okay=False, path_type=Path),
    default="p2d.txt",
)
def main(output: Path) -> None:
    """Write the checks of the D = p^2 D_0 to OUTPUT (default: p2d.txt)."""
    with output.open("wt", encoding="utf8") as fp:
        for d_0, p in product(KNOWN_FSDS, PRIMES):
            d = p * p * d_0
            if d in KNOWN_FSDS:
                fp.write(f"{d_0} {p} {d} known_fsd\n")
            elif (w := witness(d)) is not None:
                a, b, c = w
                fp.write(f"{d_0} {p} {d} {a} {b} {c}\n")
            else:
                fp.write(f"{d_0} {p} {d} new_fsd\n")


if __name__ == "__main__":
    main()
