#include "log.h"

#include <stdarg.h>
#include <stdio.h>
#include <time.h>

void log_printf(const char *format, ...)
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

void log_bound(const uint32_t *primes, rci_t k, rci_t l)
{
    if (l == 0)
        log_printf("k=%d p_k=%u -> didn't find offset\n", k, primes[k - 1]);
    else
    {
        const long double d_min = 4 * (long double)primes[k + l - 1] * primes[k + l - 1];
        log_printf("k=%d p_k=%u -> l=%d d_min=%.0Lf\n", k, primes[k - 1], l, d_min);
    }
}
