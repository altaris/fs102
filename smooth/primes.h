#ifndef PRIMES_H
#define PRIMES_H

#include <stdint.h>

/**
 * @brief Return the n first odd primes p_1 = 3, p_2 = 5, ..., p_n, in a new
 *        array to be freed by the caller.
 */
uint32_t *init_primes(uint64_t n);

#endif
