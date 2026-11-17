#ifndef MATRIX_H
#define MATRIX_H

#include <stdint.h>

#include <m4ri/m4ri.h>

/**
 * @brief Return the (L + 1) x (K + 3) augmented matrix [A | 1], with
 *        A = A_{K,L} of the notes, in a new matrix to be freed by the caller
 *        with mzd_free.
 * @param primes The odd primes p_1 = 3, p_2 = 5, ..., at least K + L of them.
 * @param k The number K >= 1 of smooth primes.
 */
mzd_t *build_a1(const uint32_t *primes, rci_t k, rci_t l);

/**
 * @brief Return whether the system A x = 1 has a solution x over F_2, given
 *        the augmented matrix [A | 1], which is overwritten.
 *
 * This is the case if and only if the last column of [A | 1] is not a pivot
 * column of its row echelon form.
 */
int has_solution(mzd_t *a1);

/** @brief Return whether the system A_{K,L} x = 1 has a solution. */
int has_solution_kl(const uint32_t *primes, rci_t k, rci_t l);

#endif
