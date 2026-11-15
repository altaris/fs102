#include "matrix.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "log.h"

mzd_t *build_a(const uint32_t *primes, rci_t k, rci_t l)
{
    mzd_t *a = mzd_init(l + 1, k + 2); // all 0's at init
    const rci_t n_blocks = (k + m4ri_radix - 1) / m4ri_radix;

    // WARNING: uses as many threads as possible, doesn't honor the
    // env. var OMP_NUM_THREADS
#pragma omp parallel num_threads(omp_get_num_procs())
    {
        uint8_t *is_nz_square_mod_p = malloc(primes[k - 1]); // see below
        if (is_nz_square_mod_p == NULL)
        {
            perror("build_a");
            exit(1);
        }

#pragma omp for schedule(dynamic)
        for (rci_t b = 0; b < n_blocks; ++b)
            for (rci_t i = b * m4ri_radix; i < MIN((b + 1) * m4ri_radix, k); ++i)
            {
                const uint64_t p = primes[i];

                memset(is_nz_square_mod_p, 0, p);
                for (uint64_t x = 1; x <= p / 2; ++x)
                    is_nz_square_mod_p[x * x % p] = 1;

                for (rci_t j = 0; j < l; ++j)
                    if (!is_nz_square_mod_p[primes[k + j] % p]) // i.e. (q_j/p) = -1
                        mzd_write_bit(a, j, i, 1);
            }
        free(is_nz_square_mod_p);
    }

    // Last two cols. for the prime 2: [q_j = 3 mod 4], [q_j = +-3 mod 8]
    for (rci_t j = 0; j < l; ++j)
    {
        const uint32_t q = primes[k + j];
        mzd_write_bit(a, j, k, q % 4 == 3);
        mzd_write_bit(a, j, k + 1, q % 8 == 3 || q % 8 == 5);
    }

    // Last row (sign row s): [p_i = 3 mod 4], then 1 and 0
    for (rci_t i = 0; i < k; ++i)
        mzd_write_bit(a, l, i, primes[i] % 4 == 3);
    mzd_write_bit(a, l, k, 1);

    return a;
}

int has_solution(const mzd_t *a)
{
    mzd_t *ones = mzd_init(a->nrows, 1);
    for (rci_t j = 0; j < a->nrows; ++j)
        mzd_write_bit(ones, j, 0, 1);
    mzd_t *a1 = mzd_concat(NULL, a, ones); // [A | 1]
    mzd_free(ones);

    const rci_t rank = mzd_echelonize(a1, 0);
    int solvable = 0;
    for (rci_t i = 0; i < a->ncols && !solvable; ++i)
        solvable = mzd_read_bit(a1, rank - 1, i);
    mzd_free(a1);

    return solvable;
}

int has_solution_kl(const uint32_t *primes, rci_t k, rci_t l)
{
    log_printf("[k=%d l=%d] building A\n", k, l);
    mzd_t *a = build_a(primes, k, l);
    log_printf("[k=%d l=%d] testing solvability\n", k, l);
    const int solvable = has_solution(a);
    log_printf("[k=%d l=%d] %s\n", k, l, solvable ? "solvable" : "not solvable");
    mzd_free(a);
    return solvable;
}
