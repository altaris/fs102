#ifndef FORMS_H
#define FORMS_H

#include <stdbool.h>
#include <stdint.h>

/**
 * Largest supported discriminant magnitude d. The exhaustive search computes
 * b^2 + d < 4d / 3, which fits in 64 bits for d < 1.38e19, and the worker's
 * wheel scan steps past its d_end by less than WHEEL_SIZE, which must not wrap
 * around.
 */
#define D_MAX_LIMIT UINT64_C(10000000000000000000)

/**
 * A binary quadratic form ax^2 + bxy + cy^2.
 */
typedef struct
{
    int64_t a, b, c;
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
bool has_type_p_witness(uint64_t d, Form *w);

/**
 * @brief Witness of a d without a type P witness, by exhaustive search.
 *
 * @param w Set to the first witness found, if any.
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
bool has_type_e_witness(uint64_t d, Form *w);

#endif
