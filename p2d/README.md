# p2d

Checks the discriminants $\Delta = -D$ with $D = p^2 D_0$, where $-D_0$ is one of
the 101 known fully symmetric discriminants (FSDs) and $p \leq 7$ is a prime.
This is the computation needed by Lemma TODO of the paper.

## Running

```sh
uv run p2d.py [OUTPUT]
```

writes the results to `OUTPUT` (default: `p2d.txt`). It takes well under a
second.

## Output

One line per pair $(D_0, p)$, in the order of `KNOWN_FSDS` then of `PRIMES`,
which is one of

| Line                | Meaning                                                       |
| ------------------- | ------------------------------------------------------------- |
| `D_0 p D known_fsd` | $D$ is one of the 101 known FSDs                              |
| `D_0 p D a b c`     | $a x^2 + b x y + c y^2$ is a witness of $D$, so $D$ is not FS |
| `D_0 p D new_fsd`   | $D$ is FS but not a known FSD (does not happen)               |

A witness is a form with $b^2 - 4ac = -D$, $0 < b < a < c$ and
$\gcd(a, b, c) = 1$. It is found by exhaustive search, as in
`has_type_e_witness` of `exhaustive/forms.c`: the first one in increasing order
of $a$, then $b$.

Of the $404$ pairs, $37$ give a known FSD, the other $367$ a witness: see
`result.txt`, the output of `uv run p2d.py result.txt`.
