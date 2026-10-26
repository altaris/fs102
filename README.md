# fs102

[![License](https://img.shields.io/badge/license-MIT-yellow?style=plastic)](https://choosealicense.com/licenses/mit/)
![GPU](https://img.shields.io/badge/brr-brr?style=plastic&logo=nvidia&label=GPU)

Searching for negative fully symmetric discriminants (FSDs), also called
negative discriminants with one class per genus.

## Installation

You will need an NVIDIA GPU installed, along with `clang` and `nvcc` (which the
`Makefile` expects in `/usr/local/cuda`). You will also need
[`uv`](https://docs.astral.sh/uv) to execute the Python scripts during
compilation and search.

```sh
sudo apt install clang cuda-toolkit
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Compilation

Simply run

```sh
make
```

This will create a directory `out` containing the following:

```
out
├── sieve_gpu.o
├── tables.h
├── tables.npz
├── viewer
└── worker
```

- `worker`: The worker executable, which is in charge of finding FSDs (see
  [Theory](#theory)).
- `viewer`: Basic tool to inspect the content of an output file (see
  [Output database](#output-database)).
- `sieve_gpu.o`: The compiled GPU sieving kernel.
- `tables.h`: Header containing constants, residue tables, and mask tables, used
  to compile the worker.
- `tables.npz`: More or less the same things as in `tables.h`, but as a NumPy
  archive. Read by the orchestrator.

## Running the worker via the orchestrator (recommended)

To cover large ranges of discriminants, it is recommended to invoke the worker
via `orchestrator.py`. For example

```sh
uv run orchestrator.py --end 1e20
```

will run several workers in parallel, one per available GPU, and scan the blocks
that end at or below $10^{20}$. It does not go up to $10^{20}$ exactly, since a
block is only scanned whole.

## Running the worker directly

To scan a single block of discriminants, you can invoke the worker directly:

```sh
out/worker N OUTPUT_FILE
```

which will cover discriminants in $[N B, (N + 1) B - 1]$, where $B$ is the block
size (see [Output database](#output-database)).

## Running the viewer

A rudimentary way to inspect the content of an output file is to use

```sh
out/viewer OUTPUT_FILE
```

which will give something that looks like this:

```
# Wheel modulus     : 313986271960080720
# Periods per block : 128
# Block size        : 40190242810890332160
# Sieve primes      : 40
2614050564704503636420 (277, 132, 2359251412188180193)
2618834542949501856532 (257, 214, 2547504419211577726)
2616790995005133539803 (263, 193, 2487443911601838001)
2617180678828627055508 (257, 200, 2545895601973372661)
2629071487490119420728 (263, 54, 2499117383545740897)
2626521156112178838027 (269, 87, 2441004791925816771)
2620424843276225453812 (269, 182, 2435339073676789486)
2615355188616770369400 (25, 20, 26153551886167703698)
2615648381251470330472 (257, 22, 2544405040127889427)
...
2623627091109221630563 (269, 163, 2438315140436079607)
2613778056365041128292 (257, 72, 2542585657942647017)
2617321847229501481155 (269, 177, 2432455248354555309)
# Number of records: 3743
```

Each record `D (a, b, c)` stands for the form $a x^2 + b x y + c y^2$ of a
non-FS discriminant $-D$. FSDs are also recorded, and the corresponding lines
look like `D FS` (literal "FS"). Every other line starts with `#`, so that the
records can be extracted with e.g. `grep -v '^#'`.

## Theory

A discriminant $\Delta = -D$ is _fully symmetric_ (FS) if every primitive
positive binary quadratic form $ax^2 + bxy + cy^2$ of discriminant $\Delta$ is
equivalent to any (and thus all) of its reflections. We also say that it has
_mirror symmetry_. To date, there are 101 known fully symmetric discriminants,
the largest (in magnitude) being $\Delta = -7392$. This repository checks that
there are no others up to a given bound, and records witnesses for difficult
cases.

### Types of discriminants

$\Delta = -D$ is not FS if and only if it has a _witness_, which is a quadratic
form $a x^2 + b x y + c y^2$ with $b^2 - 4ac = \Delta$, $0 < b < a < c$, and
$\gcd(a, b, c) = 1$. We sort discriminants into 5 types:

- **Fully symmetric** (FS): what we are looking for.
- **Type $\mathbf{A}$**: $D$ has a witness with $a \leq 251$ a prime number
  (type $\mathbf{A_p}$ if $a = p$).
- **Type $\mathbf{F_2}$**: $D$ doesn't have type $\mathbf{A}$, is _large_ (i.e.
  $\geq 252005$, see the paper), and $2$ divides the conductor $\mathfrak{f}$ of
  $\Delta$. If $\Delta / 4$ is not FS, neither is $\Delta$.
- **Type $\mathbf{F_3}$**: $D$ doesn't have type $\mathbf{A}$, is _large_ (i.e.
  $\geq 252005$, see the paper), and $3 \mid \mathfrak{f}$. If $\Delta / 9$ is
  not FS, neither is $\Delta$.
- **Type $\mathbf{E}$**: otherwise.

Type $\mathbf{F_p}$ can be defined for any prime $p$. For $p \geq 5$ (type
$\mathbf{F_+}$), a large enough $D$ is never FS: it has an explicit witness with
$a = p^2$ (see the paper). The wheels currently only use $p \in \{ 2, 3 \}$.

### Checking if a discriminant has type $\mathbf{A}$

If $\Delta = -D$ is a nonzero square mod $p$, where $p \leq 251$ is an _odd_
prime, then it might have type $\mathbf{A}$. The potential witness in question
is $Q = p
x^2 + b x y + c y^2$ where

1. for $b_0$ a chosen root of $-D$ mod $p$, $b = b_0$ if $b_0$ has the same
   parity as $D$, or $b = p - b_0$ otherwise;
2. $c = (D + b^2) / 4p$.

If $c > p$, then $Q$ is indeed a witness and we can conclude that $\Delta$ has
type $\mathbf{A}$. This holds automatically for large discriminants. For small
discriminants, this has to be checked explicitly, and witnesses are stored in an
output database.

The case $p = 2$ has its own test called _Swift's test (a)_.

### Checking a type $\mathbf{F_2}$ or $\mathbf{F_3}$ discriminant

To avoid repeating ourselves, let $p \in \{ 2, 3 \}$. If $p | \mathfrak{f}$,
then $\Delta / p^2$ is a discriminant. We have a chain

$$ D \to D/p^2 \to D/p^4 \to ... \to D/p^{2k} = D'$$

with $k$ maximal for the property that $p^k | \mathfrak{f}$ and $D/p^{2k}$ is
large. $D'$ is called the _root_ of $D$.

If any discriminant in the chain is not FS, then no element preceding it can be
FS. However, if any element is FS, then all "upstream" elements are checked
until a non-FS discriminant is found, since no discriminant further up the chain
can be FS either. This is called _chain climbing_.

That was the simple version. However, in our work, we consider type
$\mathbf{F_2}$ and $\mathbf{F_3}$ _simultaneously_. In this case, rather than
linear chains, we deal with directed graphs, where nodes are discriminants and
edges look like $D \to D/p^2$ with $p
= 2$ or $p = 3$. Using a simple rule, we
can reduce this graph to a spanning tree and climb that instead.

The upshot is that if a large FSD $D$ is discovered, all discriminants
$2^{2 k}
3^{2 l} D$ are immediately checked until all branches lead to a non-FS
discriminant or go beyond the search upper bound.

### Checking a type $\mathbf{E}$ discriminant

Some discriminants survive all the quick tests above. In this case, an
exhaustive search over the primitive reduced forms of that discriminant has to
be performed. If an asymmetric form is found, then $\Delta$ has type
$\mathbf{E}$. In this case, $D$ along with a witness is stored in an output
file. If not, then $\Delta$ is FS, and it is stored as well of course 😉

## Output database

The worker produces binary _block_ files, containing the results of a scan over
a block, which is an interval of discriminant magnitudes of the form
$[N B,
(N + 1) B - 1]$, where $B = 128 W$ is the _block size_,
$W = 313986271960080720$ is the _wheel modulus_, and $128$ stands for the _number of
periods per block_.

Each file contains a header and a sequence of records.

| Part    | Size          | Content                                                                     |
| ------- | ------------- | --------------------------------------------------------------------------- |
| Header  | 17 bytes      | $W$ and the number of periods per block (64 bits each), number of sieve primes (8 bits) |
| Records | 32 bytes each | $D$ (128 bits), $a$ and $b$ (64 bits each)                                  |

All integers are unsigned and little-endian, and $D$ is written as its low 64
bits, then its high 64 bits. The records are in no particular order.

The header determines all the parameters of the worker: the factors of $W$ are
the wheel primes ($2$ and the smallest odd primes) with their exponents, and
the sieve primes are the next odd primes, which gives the odd primes used to
define type $\mathbf{A}$. The block index $N$ is not in the header: it is the
file name, see `orchestrator.py`.

A type $\mathbf{E}$ or small type $\mathbf{A}$ discriminant $\Delta = -D$ is
recorded as $(D, a, b)$. The witness is of course $a x^2 + b x y + c y^2$ where
$c = (b^2 + D)/4a$. A FS $D$ is recorded as $(D, 0, 0)$.

Large type $\mathbf{A}$ discriminants are not recorded. Neither are type
$\mathbf{F_2}$ or $\mathbf{F_3}$ ones, unless they were reached while tree
climbing. This policy is explained in more detail in the paper. The FS
discriminants are also listed in `results/fsd-<machine>.txt`, where `<machine>`
is some descriptor of the current machine, see `orchestrator.py --help`.
