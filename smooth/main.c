#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "matrix.h"
#include "primes.h"

typedef struct
{
    rci_t k;
    rci_t l;
} bound_t;

/** @brief As printf, but prefixed with a timestamp and flushed. */
static void log_printf(const char *format, ...)
{
    const time_t now = time(NULL);
    char timestamp[20]; // YYYY-MM-DD HH:MM:SS
    strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S", localtime(&now));
    printf("%s ", timestamp);

    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    fflush(stdout);
}

/** @brief Log the bound (K, L), or that K failed if L = 0. */
static void log_bound(const uint32_t *primes, rci_t k, rci_t l)
{
    if (l > 0)
    {
        const long double d_min = 4 * (long double)primes[k + l - 1] * primes[k + l - 1];
        log_printf("k=%d l=%d p_k=%u d_min=%.0Lf\n", k, l, primes[k - 1], d_min);
    }
    else
        log_printf("k=%d failed\n", k);
}

/**
 * @brief Return an L <= L_max such that the system A_{K,L} x = 1 has no
 *        solution, or 0 if there is none.
 *
 * The L tried are 1, 2, 4, 8, ..., then L_max. With minimize_l, the smallest
 * such L is then found by binary search.
 *
 * @param primes The odd primes p_1 = 3, p_2 = 5, .... There must be at least
 *               K + L_max of them.
 * @param k The number K >= 1 of smooth primes.
 */
static rci_t check_smoothness_bound(const uint32_t *primes, rci_t k, rci_t l_max, int minimize_l)
{
    if (l_max < 1)
        return 0;

    rci_t l_low = 0;
    rci_t l_high = 0;
    for (rci_t l = 1;; l = MIN(2 * l, l_max))
    {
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

    while (l_high - l_low > 1)
    {
        // Loop invariants:
        // 1. A_{K,L_low} x = 1 has a solution,
        // 2. A_{K,L_high} x = 1 doesn't
        const rci_t l = l_low + (l_high - l_low) / 2;
        if (has_solution_kl(primes, k, l))
            l_low = l;
        else
            l_high = l;
    }
    return l_high;
}

/**
 * @brief Return the largest K <= K_max such that the system A_{K,L} x = 1 has
 *        no solution for some L <= n_primes - K, with the smallest such L, or
 *        (0, 0) if there is no such K.
 *
 * Then there are no p_K-smooth fundamental new FSDs with D > 4 p_{K+L}^2.
 *
 * The binary search on K is exact since the property is monotone in K: if
 * A_{K+1,L} x = 1 has no solution, then neither has A_{K,L+1} x = 1. Indeed,
 * a solution x of the latter, extended with x_{K+1} = 0, would solve the
 * former: its rows are those of the latter except r(p_{K+1}), with one more
 * column for p_{K+1}. And L + 1 <= n_primes - K if L <= n_primes - (K + 1).
 *
 * @param primes The odd primes p_1 = 3, p_2 = 5, ..., at least n_primes of them.
 * @param n_primes The bound on K + L.
 * @param k_max The largest K to try, which bounds the size of the matrices.
 */
static bound_t find_smoothness_bound(const uint32_t *primes, rci_t n_primes, rci_t k_max)
{
    rci_t k_high = MIN(k_max, n_primes - 1);
    if (k_high < 1)
        return (bound_t){0, 0};

    const rci_t l = check_smoothness_bound(primes, k_high, n_primes - k_high, 1);
    log_bound(primes, k_high, l);
    if (l > 0)
        return (bound_t){k_high, l};

    bound_t bound = {0, 0};
    while (k_high - bound.k > 1)
    {
        // Loop invariants:
        // 1. bound.k = 0 or is a smoothness bound with L = bound.l;
        // 2. k_high is not a smoothness bound
        const rci_t k = bound.k + (k_high - bound.k) / 2;
        const rci_t l = check_smoothness_bound(primes, k, n_primes - k, 0);
        if (l > 0)
            bound = (bound_t){k, l};
        else
            k_high = k;
    }

    if (bound.k > 0) // Redo the check but this time minimize L
    {
        bound.l = check_smoothness_bound(primes, bound.k, bound.l, 1);
        log_bound(primes, bound.k, bound.l);
    }

    return bound;
}

/** @brief Print the usage and exit. */
static void usage(void)
{
    fprintf(stderr, "usage: worker N_PRIMES K_MAX, with 1 <= K_MAX < N_PRIMES\n");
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
    if (argc != 3)
        usage();
    const rci_t n_primes = parse_positive_int(argv[1]);
    const rci_t k_max = parse_positive_int(argv[2]);
    if (k_max >= n_primes)
        usage();

    log_printf("start n_primes=%d k_max=%d\n", n_primes, k_max);
    uint32_t *primes = init_primes(n_primes);
    log_printf("initialized prime table\n");
    const bound_t bound = find_smoothness_bound(primes, n_primes, k_max);
    if (bound.k == 0)
        log_printf("no smoothness bound found\n");
    free(primes);
    log_printf("done\n");
    return 0;
}
