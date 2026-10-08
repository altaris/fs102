#ifndef FORMS_H
#define FORMS_H

#include <stdbool.h>
#include <stdint.h>

/**
 * Discriminant magnitudes beyond 64 bits. A GCC/Clang extension, not C99.
 */
typedef unsigned __int128 uint128_t;

/**
 * Largest supported discriminant magnitude d, 10^33, used for bounds checks.
 */
#define D_MAX_LIMIT ((uint128_t)UINT64_C(1000000000000000000) * UINT64_C(1000000000000000))

/**
 * A binary quadratic form ax^2 + bxy + cy^2, with a, b > 0. c can exceed 64
 * bits when d does.
 */
typedef struct
{
    uint64_t a, b;
    uint128_t c;
} Form;

/**
 * @brief Number of primes in P, i.e. NUM_PRIMES of the tables this was built
 *        with.
 */
int forms_num_primes(void);

/**
 * @brief Type P witness of d, at 2 or else at the first prime of PRIMES that
 *        gives one.
 *
 * Valid for every d, unlike the worker's has_type_p_witness_fast(), which
 * needs d >= FAST_D_MIN, only checks odd primes and returns no witness.
 *
 * @param w Set to the witness, if any.
 * @return true iff d is type P.
 */
bool has_type_p_witness(uint128_t d, Form *w);

/**
 * @brief Witness of a d without a type P witness, by exhaustive search.
 *
 * @param d At most D_MAX_LIMIT.
 * @param w Set to the first witness found, if any.
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
bool has_type_e_witness(uint128_t d, Form *w);

#endif
