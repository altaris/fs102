#ifndef FORMS_H
#define FORMS_H

#include <stdbool.h>
#include <stdint.h>

/**
 * Warning: GCC/Clang extension, not C99.
 */
typedef unsigned __int128 uint128_t;

/**
 * 1e33, the largest supported discriminant magnitude.
 */
#define D_MAX ((uint128_t)UINT64_C(1000000000000000000) * UINT64_C(1000000000000000))

/**
 * Represents a binary quadratic form ax^2 + bxy + cy^2, with a potentially very
 * large c (128 bits), but relatively small a and b (64 bits).
 */
typedef struct
{
    uint64_t a, b;
    uint128_t c;
} Form;

/**
 * @brief Type A witness of d, at 2 or else at the first prime of PRIMES that
 *        gives one.
 *
 * Valid for every d, unlike the wheels and the sieveing method, which need d >=
 * LARGE_D_MIN and are not constructive.
 *
 * @param d At most D_MAX
 * @param w Set to the witness, if any is found.
 * @return true iff d is type A.
 */
bool has_type_a_witness(uint128_t d, Form *w);

/**
 * @brief Witness of a d without a type A witness, by exhaustive search.
 *
 * @param d At most D_MAX.
 * @param w Set to the witness, if any is found.
 * @return true if a witness was found (d is NOT FS), false otherwise (so d IS
 *         FS).
 */
bool has_type_e_witness(uint128_t d, Form *w);

#endif
