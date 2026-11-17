# Smooth search

## M4RI

The linear algebra over $\mathbb{F}_2$ is done by
[M4RI](https://github.com/malb/m4ri), linked statically. You will need Autoconf,
Automake and GNU Libtool to generate the build machinery, and a C compiler with
OpenMP:

```sh
sudo apt install autoconf automake libtool
```

Then, from `smooth/`:

```sh
git clone https://github.com/malb/m4ri.git
cd m4ri
git checkout 20260122
autoreconf --install
./configure --enable-openmp
make -j"$(nproc)"
make -j"$(nproc)" check  # optional
```

## Compilation

Once M4RI is built, run `make` from `smooth/`. It creates the program
`out/worker`, which takes the number of primes `N_PRIMES` (the bound on
$K + L$), and the smallest and largest $K$ to try, `K_MIN` and `K_MAX`, e.g.

```sh
out/worker 1000000 1 100000
```

## Minimal offsets

`sweep.py` runs the worker (`--worker`, by default `out/worker`) for each $K$
in `[K_MIN, K_MAX]` to find the smallest offset $L$, saves the results to
`results/offsets_K_MIN_K_MAX.csv` (with $p_K$ and $d_{min}$), the
histogram of the $L - K$ to `results/offsets_K_MIN_K_MAX_k.png`, and
the plot of $L$ against $K$ to `results/offsets_K_MIN_K_MAX_l.png`, e.g.

```sh
uv run sweep.py 1 1000
```

The CSV is updated as the results come. When it already exists, the $K$ in it
are not rerun, including those for which no $L$ was found.
