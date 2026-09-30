"""Write the square roots of -r modulo a prime p, for every r in [0, p).

This script is deliberately dumb: it tries every x and uses nothing but
integer arithmetic, so that it is as easy as possible to audit.

The output has one line per r = 0, 1, ..., p - 1:

    r x1 x2     if x1 < x2 are the x in [0, p) with x * x + r = 0 mod p
    r x         if x is the only one (this only happens for r = 0, x = 0)
    r -         if there is none
"""

from pathlib import Path

import click


def is_prime(n: int) -> bool:
    """Return whether n is prime, by trying every divisor."""
    if n < 2:
        return False
    return all(n % k != 0 for k in range(2, n))


@click.command()
@click.argument("p", type=int)
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
def main(p: int, output: Path) -> None:
    """Write the square roots of -r modulo the odd prime P to OUTPUT."""
    if not is_prime(p) or p == 2:
        msg = f"{p} is not an odd prime"
        raise click.BadParameter(msg, param_hint="P")

    lines = []
    for r in range(p):
        roots = [x for x in range(p) if (x * x + r) % p == 0]
        if roots:
            lines.append(" ".join(str(n) for n in [r, *roots]))
        else:
            lines.append(f"{r} -")

    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
