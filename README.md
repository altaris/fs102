# fs102

A search for fully symmetric negative discriminants. A discriminant
$\Delta = -D$ is _fully symmetric_ (FS) if every primitive positive binary
quadratic form $ax^2 + bxy + cy^2$ of discriminant $\Delta$ has a mirror
symmetry. The 101 known ones go up to $D = 7392$. This repository checks, with
elementary arguments on reduced forms only, that there are no others up to
$D = 10^{19}$, and keeps a checkable proof for every $D$.

## Witnesses, type 0 and type 1

$\Delta = -D$ is not FS if and only if it has a _witness_: integers $(a, b, c)$
with

$$0 < b < a < c, \qquad 4ac = b^2 + D, \qquad \gcd(a, b, c) = 1.$$

We sort discriminants into 3 types:

- **Fully symmetric**.
- **Type 0**: $D$ has a witness with $a = p$, where $p$ is one of the 53
  smallest odd primes $3, 5, \dots, 251$.
- **Type 1**: otherwise.

### Checking a type 0 witness

The file `roots/p.txt` lists the square roots $x$ of $-r \bmod p$ for all class
$r \in \mathbb{Z}/p\mathbb{Z}$ if some exist. They are written by
`scripts/compute_roots.py`.

If $\Delta = -D$ is such that $-D$ has a nonzero square root mod $p$ for some
prime $p \in \{ 3, 5, \dots, 251 \}$ with $D > 4p^2$, then $\Delta$ is type 0.
Specifically, the witness in question is

$$p x^2 + b x y + c y^2$$

with

1. for $r$ a chosen root of $-D$ mod $p$, $b = r$ if $r$ has the same parity as
   $D$, or $b = p - r$ otherwise;
2. $c = (D + b^2) / 4p$.

For smaller $D$, this is a witness as soon as $c > p$.

### Checking a type 1 witness

Type 1 discriminants, along with a witness, are stored in a database that
`scripts/orchestrator.py` and `src/worker.c` generate.

`scripts/orchestrator.py` runs the worker over chunks $[c_s, c_e]$ of
discriminant magnitude $D$, and the worker records the $D$ not of type 0.

| Part    | Size          | Content                                                                           |
| ------- | ------------- | --------------------------------------------------------------------------------- |
| header  | 17 bytes      | $c_s$ and $c_e$ (64 bits each), number of primes (8 bits) used to define type 0's |
| records | 16 bytes each | $D$ (64 bits), $a$ and $b$ (32 bits each), in increasing order of $D$             |
| trailer | 16 bytes      | 128 bits of just `1`'s                                                            |

A type 1 $D$ is recorded as $(D, a, b)$. The witness is of course
$a x^2 + b x y + c y^2$ where $c = (b^2 + D)/4a$. A fully symmetric $D$ is
recorded as $(D, 0, 0)$. A type 0 $D$ has no record. The fully symmetric
discriminants are also stored in `results/fsd.txt`.
