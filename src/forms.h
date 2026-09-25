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
 * @brief Type 0 witness of d, at the first prime of PRIMES that gives one.
 *
 * @param w Set to the witness, if any.
 * @return true iff d is type 0.
 */
bool has_type_0_witness(uint64_t d, Form *w);

/**
 * @brief Witness of a d that is not type 0, by exhaustive search.
 *
 * @param w Set to the first witness found, if any.
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
bool has_type_1_witness(uint64_t d, Form *w);

/**
 * @brief Check that f is a witness for d: 0 < b < a < c, 4ac = b^2 + d and
 *        gcd(a, b, c) = 1.
 */
bool is_witness(uint64_t d, Form f);

#endif
