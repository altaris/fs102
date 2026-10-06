# fs102

A search for fully symmetric negative discriminants. A discriminant
$\Delta = -D$ is _fully symmetric_ (FS) if every primitive positive binary
quadratic form $ax^2 + bxy + cy^2$ of discriminant $\Delta$ has a mirror
symmetry. The 101 known ones go up to $D = 7392$. This repository checks, with
elementary arguments on reduced forms only, that there are no others up to
$D = 10^{19}$, and keeps a checkable proof for every $D$.

## Witnesses, type P, type C2 and type E

$\Delta = -D$ is not FS if and only if it has a _witness_: integers $(a, b, c)$
with

$$0 < b < a < c, \qquad 4ac = b^2 + D, \qquad \gcd(a, b, c) = 1.$$

We sort discriminants into 4 types, each excluding the previous ones:

- **Fully symmetric**.
- **Type P**: $D$ has a witness with $a = p \in P$, where $P$ is the set of
  $2$ and the 53 smallest odd primes $3, 5, \dots, 251$.
- **Type C2**: $D \geq 252005$ and $2$ divides the conductor of $\Delta$. This
  is equivalent to the condition that $D \equiv 0, 12 \bmod 16$. If $\Delta / 4$
  is not FS, neither is $\Delta$.
- **Type E**: otherwise. A witness is then found by an exhaustive search.

### Checking a type P witness

The file `roots/p.txt` lists the square roots $x$ of $-r \bmod p$ for all class
$r \in \mathbb{Z}/p\mathbb{Z}$ if some exist. They are written by
`scripts/compute_roots.py`.

If $\Delta = -D$ is such that $-D$ has a nonzero square root mod $p$ for some
prime $p \in \{ 3, 5, \dots, 251 \}$ with $D > 4p^2$, then $\Delta$ is type P.
Specifically, the witness in question is

$$p x^2 + b x y + c y^2$$

with

1. for $r$ a chosen root of $-D$ mod $p$, $b = r$ if $r$ has the same parity as
   $D$, or $b = p - r$ otherwise;
2. $c = (D + b^2) / 4p$.

For smaller $D$, this is a witness as soon as $c > p$.

For $p = 2$, this is Swift's test (a) (J. D. Swift, _Bull. Amer. Math. Soc._
54 (1948), 560–561): if $D \equiv 7 \bmod 8$ and $D > 15$, the witness is
$2x^2 + xy + cy^2$ with $c = (D + 1)/8$. Indeed $8$ divides $D + 1$,
$0 < 1 < 2 < c$, and $b = 1$ makes it primitive. The exceptions $D = 7$ and
$D = 15$ are FS.

### Checking a type C2 discriminant

Follow $D \to D/4 \to D/16 \to \dots$ while the value is type C2. The chain ends
at some $D' = D/4^k$. If it is of type P or E, it is not FS, and then neither is
$D$. Note that $D'$ cannot be one of the known 101 FSD. By definition, a C2
discriminant $D$ has magnitude $\geq 252005$, and so
$D/4 \geq 252005 / 4 > 7392$.

However, if $D'$ is FS, then $D$ could be FS too. This is why, whenever the
worker finds an FS value $F$ with $4F \geq 252005$, it checks $4F$ directly
right away, then $16F$ if $4F$ happens to be FS, and so on until $10^{19}$
is reached or a non-FS discriminant is found. Good to note that since
$252005 / 4 > 7392$, this search never happens with the known 101 FSDs.

### Checking a type E witness

Type E discriminants, along with a witness, are stored in a database that
`scripts/orchestrator.py` and `src/worker.c` generate.

`scripts/orchestrator.py` runs the worker over chunks $[c_s, c_e]$ of
discriminant magnitude $D$, and the worker records the $D$ that are neither type
P nor type C2, the $D < 252005$, and the $D$ it checks when climbing a chain. So
a chunk
file holds the records of the $D$ whose chain starts in $[c_s, c_e]$, the start
being the first of $D, D/4, D/16, \dots$ that is not type C2.

| Part    | Size          | Content                                                                                                 |
| ------- | ------------- | ------------------------------------------------------------------------------------------------------- |
| header  | 17 bytes      | $c_s$ and $c_e$ (64 bits each), number of odd primes (8 bits) used to define type P; $2$ is always used |
| records | 16 bytes each | $D$ (64 bits), $a$ and $b$ (32 bits each), in no particular order                                       |
| trailer | 16 bytes      | 128 bits of just `1`'s                                                                                  |

A type E $D$ is recorded as $(D, a, b)$. The witness is of course
$a x^2 + b x y + c y^2$ where $c = (b^2 + D)/4a$. A fully symmetric $D$ is
recorded as $(D, 0, 0)$. A type P $D < 252005$ is recorded with its type P
witness, since it is computed anyway. A larger type P $D$ has no record, since
its witness is recomputed as above, and neither has a type C2 $D$, unless the
worker checked it when climbing a chain, in which case it is recorded with its
witness. The fully symmetric
discriminants are also stored in `results/fsd.txt`.
