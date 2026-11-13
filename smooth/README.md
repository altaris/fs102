# Smooth search

## M4RI

The linear algebra over $\mathbb{F}_2$ is done by
[M4RI](https://github.com/malb/m4ri), built with OpenMP from a local clone in
`smooth/m4ri` (ignored by git) and linked statically: nothing is installed
system-wide.

You will need Autoconf, Automake and GNU Libtool to generate the build
machinery, and a C compiler with OpenMP:

```sh
sudo apt install autoconf automake libtool
```

Then, from `smooth/`:

```sh
git clone https://github.com/malb/m4ri.git
cd m4ri
git checkout release-20240729
autoreconf --install
./configure --enable-openmp
make -j"$(nproc)"
make -j"$(nproc)" check
```

`./configure` should report
`checking for OpenMP flag of C compiler... -fopenmp`. The build produces the
static library `m4ri/.libs/libm4ri.a`, and the headers in `m4ri/m4ri/`
(including the generated `m4ri_config.h`). A program includes `<m4ri/m4ri.h>`
and is linked with

```sh
gcc -fopenmp -Im4ri program.c m4ri/.libs/libm4ri.a -lm
```

The programs of `smooth/` are compiled with GCC, like M4RI, so that both use
GNU's OpenMP runtime `libgomp`.

## Compilation

Once M4RI is built, run `make` from `smooth/`: it creates the program
`out/smooth`. The parameters `N_PRIMES` and `K_MAX` are in `constants.h`.
