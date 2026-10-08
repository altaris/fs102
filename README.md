# fs102

A search for fully symmetric negative discriminants. A discriminant
$\Delta = -D$ is _fully symmetric_ (FS) if every primitive positive binary
quadratic form $ax^2 + bxy + cy^2$ of discriminant $\Delta$ has a mirror
symmetry. The 101 known ones go up to $D = 7392$. This repository checks, with
elementary arguments on reduced forms only, that there are no others up to a
given bound, and keeps a checkable proof for every $D$. The discriminant
magnitudes are 128-bit integers, and the code supports $D \leq 10^{33}$.

## Witnesses, type P, type C2, type C3 and type E

$\Delta = -D$ is not FS if and only if it has a _witness_: integers $(a, b, c)$
with

$$0 < b < a < c, \qquad 4ac = b^2 + D, \qquad \gcd(a, b, c) = 1.$$

We sort discriminants into 5 types, each excluding the previous ones:

- **Fully symmetric**.
- **Type P**: $D$ has a witness with $a = p \in P$, where $P$ is the set of
  $2$ and the 53 smallest odd primes $3, 5, \dots, 251$.
- **Type C2**: $D \geq 252005$ and $2$ divides the conductor of $\Delta$. This
  is equivalent to the condition that $D \equiv 0, 12 \bmod 16$. If $\Delta / 4$
  is not FS, neither is $\Delta$.
- **Type C3**: $D \geq 252005$ and $3$ divides the conductor of $\Delta$. This
  is equivalent to the condition that $D \equiv 0 \bmod 9$. If $\Delta / 9$ is
  not FS, neither is $\Delta$.
- **Type E**: otherwise. A witness is then found by an exhaustive search.

### Checking a type P witness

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

### Checking a type C2 or C3 discriminant

The _parent_ of a type C2 or C3 $D$ is $D/9$ if $9$ divides $D$, and $D/4$
otherwise. Follow $D \to$ its parent $\to$ its parent's parent $\to \dots$
while the value is type C2 or C3. The chain ends at some $D'$, the _root_ of
$D$. If it is of type P or E, it is not FS, and then neither is $D$. Note that
$D'$ cannot be one of the known 101 FSD. By definition, a C2 or C3
discriminant $D$ has magnitude $\geq 252005$, and so its parent is
$\geq 252005 / 9 > 7392$.

However, if $D'$ is FS, then $D$ could be FS too. This is why, whenever the
worker finds an FS value $F$, it checks right away the values $9F$, and $4F$
if $9$ does not divide $F$, that are $\geq 252005$ (and $\leq 10^{33}$), then
climbs the same way from each of them that happens to be FS. This reaches each
$4^a 9^b F$ once, from its parent. Good to note that since
$252005 / 9 > 7392$, this search never happens with the known 101 FSDs.

### Checking a type E witness

Type E discriminants, along with a witness, are stored in a database that
`orchestrator.py` and the worker generate. The worker sieves on the GPU, in
`worker.py`, and decides each $D$ on the CPU, in `worker.c`: the GPU sieve only
skips the rows of residues without a survivor, so the database is the same as
if the CPU had scanned everything.

`orchestrator.py` runs the worker over blocks of discriminant
magnitude $D$: with $W$ the size of the wheel of the worker, block $N$ is
$[64 N W, 64 (N + 1) W - 1]$. The worker records the $D$ that are neither type
P nor type C2 nor type C3, the $D < 252005$, and the $D$ it checks when
climbing a chain. So a block file holds the records of the $D$ whose root is in
the block.

| Part    | Size          | Content                                                                                             |
| ------- | ------------- | --------------------------------------------------------------------------------------------------- |
| header  | 17 bytes      | $W$ and $N$ (64 bits each), number of odd primes (8 bits) used to define type P; $2$ is always used |
| records | 32 bytes each | $D$ (128 bits), $a$ and $b$ (64 bits each), in no particular order                                  |
| trailer | 32 bytes      | 256 bits of just `1`'s                                                                              |

All integers are unsigned and little-endian; $D$ is written as its low 64 bits,
then its high 64 bits.

A type E $D$ is recorded as $(D, a, b)$. The witness is of course
$a x^2 + b x y + c y^2$ where $c = (b^2 + D)/4a$. A fully symmetric $D$ is
recorded as $(D, 0, 0)$. A type P $D < 252005$ is recorded with its type P
witness, since it is computed anyway. A larger type P $D$ has no record, since
its witness is recomputed as above, and neither has a type C2 or C3 $D$, unless the
worker checked it when climbing a chain, in which case it is recorded with its
witness. The fully symmetric
discriminants are also stored in `results/fsd.txt`.

## Running

The worker needs an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and clang:
uv installs JAX with its own CUDA libraries, so only the NVIDIA driver is
needed. `make` builds the C half of the worker and its tables in `out/`, then
`uv run orchestrator.py` scans the blocks up to $10^{20}$ (see `--help`), one
worker per GPU, into `results/`.
