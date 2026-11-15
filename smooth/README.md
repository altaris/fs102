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
