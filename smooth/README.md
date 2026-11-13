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
`out/worker`. The parameters `N_PRIMES` and `K_MAX` are in `constants.h`.
