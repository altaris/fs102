#ifndef LOG_H
#define LOG_H

#include <stdint.h>

#include <m4ri/m4ri.h>

/** @brief As printf, but prefixed with a timestamp and flushed. */
void log_printf(const char *format, ...) __attribute__((format(printf, 1, 2)));

/**
 * @brief Log the bound (K, L) with p_K and d_min = 4 p_{K+L}^2, or that no L
 *        was found if L = 0.
 */
void log_bound(const uint32_t *primes, rci_t k, rci_t l);

#endif
