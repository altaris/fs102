# fs102

[![License](https://img.shields.io/badge/license-MIT-yellow?style=plastic)](https://choosealicense.com/licenses/mit/)
![GPU](https://img.shields.io/badge/brr-brr?style=plastic&logo=nvidia&label=GPU)

Searching for negative fully symmetric discriminants (FSDs), also called
negative discriminants with one class per genus.

## Fully symmetric discriminants

A discriminant $\Delta = -D$ is _fully symmetric_ (FS) if every primitive
positive binary quadratic form $ax^2 + bxy + cy^2$ of discriminant $\Delta$ is
equivalent to any (and thus all) of its reflections. We also say that it has
_mirror symmetry_. To date, there are 101 known fully symmetric discriminants,
the largest (in magnitude) being $\Delta = -7392$. This repository searches for
others, or checks that there are none up to a given bound.

## Repository layout

- `lib/`: code shared by the searches, e.g. `forms.{c,h}` (binary quadratic
  forms and the type $\mathbf{A}$ and $\mathbf{E}$ witness searches).
- `exhaustive/`: the exhaustive (brute-force) search: the worker, its GPU
  sieve, its tables, the viewer, the orchestrator and their `Makefile`. See
  [its README](exhaustive/README.md).
- `smooth/`: the smooth search, which proves that no new FSD has a $p_K$-smooth
  fundamental part, for $K$ as large as possible, by linear algebra over
  $\mathbb{F}_2$ with [M4RI](https://github.com/malb/m4ri). See
  [its README](smooth/README.md).
- `p2d/`: checks the discriminants $p^2 D_0$, for the known FSDs $-D_0$ and
  primes $p \leq 7$, needed to reduce to fundamental discriminants. See
  [its README](p2d/README.md).

The Python dependencies (`pyproject.toml`, `uv.lock`) are shared, at the root.

## Installation

You will need an NVIDIA GPU installed, along with `clang` and `nvcc` (which the
`exhaustive/Makefile` expects in `/usr/local/cuda`). You will also need
[`uv`](https://docs.astral.sh/uv) to execute the Python scripts during
compilation and search.

```sh
sudo apt install clang cuda-toolkit
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The smooth search needs no GPU, but GCC and a local build of M4RI: see
[`smooth/README.md`](smooth/README.md).
