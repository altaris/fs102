#include "primes.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * @brief Return an upper bound of the n-th prime (counting 2 as the first).
 *
 * p_n < n (ln n + ln ln n) for n >= 6 (Rosser and Schoenfeld, 1962), and
 * p_n <= 11 for n <= 5.
 */
static uint64_t nth_prime_bound(uint64_t n)
{
    if (n < 6)
        return 11;
    const double x = (double)n;
    return (uint64_t)ceil(x * (log(x) + log(log(x))));
}

/**
 * Sieve of Eratosthenes on the odd numbers, up to a bound of p_n, which is the
 * (n + 1)-th prime.
 */
uint32_t *init_primes(uint64_t n)
{
    const uint64_t bound = nth_prime_bound(n + 1);
    if (bound > UINT32_MAX)
    {
        fprintf(stderr, "init_primes: the primes would not fit in 32 bits\n");
        exit(1);
    }

    // composites[k] = 1 if 2k+1 is composite, k>0
    uint8_t *composites = calloc(bound / 2 + 1, 1);
    uint32_t *primes = malloc(n * sizeof(uint32_t));
    if (composites == NULL || primes == NULL)
    {
        perror("init_primes");
        exit(1);
    }

    for (uint64_t p = 3; p * p <= bound; p += 2)
        if (!composites[p / 2]) // p is prime
            for (uint64_t m = p * p; m <= bound; m += 2 * p)
                composites[m / 2] = 1;

    uint64_t i = 0;
    for (uint64_t k = 1; k <= bound / 2 && i < n; ++k)
        if (!composites[k])
            primes[i++] = (uint32_t)(2 * k + 1);
    free(composites);

    return primes;
}
