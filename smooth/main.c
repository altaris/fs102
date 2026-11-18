#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "log.h"
#include "matrix.h"
#include "primes.h"

typedef struct
{
    rci_t k;
    rci_t l;
} bound_t;

/**
 * @brief Return the smallest offset of K in (L_low, L_high] by binary search,
 *        given that L_low is not an offset and L_high is.
 */
static rci_t minimize_offset(const uint32_t *primes, rci_t k, rci_t l_low, rci_t l_high)
{
    while (l_high - l_low > 1)
    {
        const rci_t l = l_low + (l_high - l_low) / 2;
        if (has_solution_kl(primes, k, l))
            l_low = l;
        else
            l_high = l;
    }
    return l_high;
}

/**
 * @brief Return an offset L <= L_max of K, or 0 if there is none.
 *
 * @param primes The odd primes p_1 = 3, p_2 = 5, .... There must be at least
 *               K + L_max of them.
 * @param k The number K >= 1 of smooth primes.
 */
__attribute__((unused)) static rci_t find_offset_naive(const uint32_t *primes, rci_t k, rci_t l_max, int minimize_l)
{
    if (l_max < 1)
        return 0;

    rci_t l_low = 0;
    rci_t l_high = 0;
    for (rci_t e = 4;; e *= 2)
    {
        const rci_t l = MIN(k + e, l_max);
        if (!has_solution_kl(primes, k, l))
        {
            l_high = l;
            break;
        }
        l_low = l;
        if (l == l_max)
            return 0;
    }
    if (!minimize_l)
        return l_high;

    return minimize_offset(primes, k, l_low, l_high);
}

/**
 * @brief Return an offset L <= L_max of K, or 0 if there is none.
 *
 * @param primes The odd primes p_1 = 3, p_2 = 5, .... There must be at least
 *               K + L_max of them.
 * @param k The number K >= 1 of smooth primes.
 */
static rci_t find_offset_prior(const uint32_t *primes, rci_t k, rci_t l_max, int minimize_l)
{
    if (l_max < 1)
        return 0;

    const rci_t g = MIN(k + 2, l_max);
    rci_t l_low;
    rci_t l_high;
    if (has_solution_kl(primes, k, g)) // g is not an offset
    {
        l_low = g;
        l_high = 0; // none found yet
        for (rci_t delta = 1; l_high == 0; delta *= 2)
        {
            if (l_low == l_max)
                return 0;
            const rci_t l = MIN(g + delta, l_max);
            if (has_solution_kl(primes, k, l))
                l_low = l;
            else
                l_high = l;
        }
        if (!minimize_l)
            return l_high;
    }
    else // g is an offset
    {
        if (!minimize_l)
            return g;
        l_high = g;
        l_low = -1; // sentinel value: no non-offsets found yet
        for (rci_t delta = 1; l_low == -1; delta *= 2)
        {
            const rci_t l = MAX(g - delta, 0);
            if (l == 0 || has_solution_kl(primes, k, l))
                l_low = l;
            else
                l_high = l;
        }
    }

    return minimize_offset(primes, k, l_low, l_high);
}

/**
 * @brief Return the largest K in [K_min, K_max] such that the system
 *        A_{K,L} x = 1 has no solution for some L <= n_primes - K, with the
 *        smallest such L, or (0, 0) if there is no such K.
 *
 * Then there are no p_K-smooth fundamental new FSDs with D > 4 p_{K+L}^2.
 *
 * @param primes The odd primes p_1 = 3, p_2 = 5, ..., at least n_primes of them.
 * @param n_primes The bound on K + L.
 * @param k_min The smallest K >= 1 to try.
 * @param k_max The largest K to try, which bounds the size of the matrices.
 */
static bound_t find_smoothness_bound(const uint32_t *primes, rci_t n_primes, rci_t k_min, rci_t k_max)
{
    rci_t k_high = MIN(k_max, n_primes - 1);
    if (k_high < k_min)
        return (bound_t){0, 0};

    const rci_t l = find_offset_prior(primes, k_high, n_primes - k_high, 1);
    log_bound(primes, k_high, l);
    if (l > 0)
        return (bound_t){k_high, l};

    bound_t bound = {k_min - 1, 0};
    while (k_high - bound.k > 1)
    {
        // Loop invariants:
        // 1. bound.k = K_min - 1 or is a smoothness bound with L = bound.l;
        // 2. k_high is not a smoothness bound
        const rci_t k = bound.k + (k_high - bound.k) / 2;
        const rci_t l = find_offset_prior(primes, k, n_primes - k, 0);
        log_bound(primes, k, l);
        if (l > 0)
            bound = (bound_t){k, l};
        else
            k_high = k;
    }

    if (bound.k < k_min)
        return (bound_t){0, 0};

    // Redo the check but this time minimize L
    bound.l = find_offset_prior(primes, bound.k, bound.l, 1);
    log_bound(primes, bound.k, bound.l);

    return bound;
}

/** @brief Print the usage and exit. */
static void usage(void)
{
    fprintf(stderr, "usage: worker N_PRIMES K_MIN K_MAX, with 1 <= K_MIN <= K_MAX < N_PRIMES\n");
    exit(1);
}

/** @brief Parse a positive int, or exit with the usage. */
static rci_t parse_positive_int(const char *arg)
{
    char *end;
    const long value = strtol(arg, &end, 10);
    if (*arg == '\0' || *end != '\0' || value < 1 || value > INT_MAX)
        usage();
    return (rci_t)value;
}

int main(int argc, char **argv)
{
    if (argc != 4)
        usage();
    const rci_t n_primes = parse_positive_int(argv[1]);
    const rci_t k_min = parse_positive_int(argv[2]);
    const rci_t k_max = parse_positive_int(argv[3]);
    if (k_min > k_max || k_max >= n_primes)
        usage();
    log_printf("n_primes=%d k_min=%d k_max=%d\n", n_primes, k_min, k_max);

    log_printf("initializing prime table\n");
    uint32_t *primes = init_primes(n_primes);

    log_printf("starting search\n");
    const bound_t bound = find_smoothness_bound(primes, n_primes, k_min, k_max);
    if (bound.k == 0)
        log_printf("no smoothness bound found\n");

    free(primes);
    log_printf("done\n");
    return 0;
}
