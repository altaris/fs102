#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tables.h"

#if NUM_PRIMES > 255
#error "NUM_PRIMES is stored in 8 bits in the dataset header"
#endif

/**
 * Largest supported d_max. The exhaustive search computes b^2 + d < 4d / 3,
 * which fits in 64 bits for d < 1.38e19, and scan_large() steps past d_max by
 * less than WHEEL_SIZE, which must not wrap around.
 */
#define D_MAX_LIMIT UINT64_C(10000000000000000000)

typedef struct
{
    int64_t a, b, c;
} Form;

/**
 * @brief 64-bit Euclidean GCD.
 *
 * Argument order does not matter: if a < b, the first iteration swaps them.
 *
 * @return gcd(a, b)
 */
static inline uint64_t gcd_2(uint64_t a, uint64_t b)
{
    if (a == 1 || b == 1)
        return 1;
    while (b)
    {
        uint64_t old_b = b;
        b = a % b;
        a = old_b;
    }
    return a;
}

/**
 * @brief GCD of three numbers.
 *
 * @return gcd(a, b, c)
 */
static inline uint64_t gcd_3(uint64_t a, uint64_t b, uint64_t c)
{
    if (a == 1 || b == 1 || c == 1)
        return 1;
    return gcd_2(gcd_2(a, b), c);
}

/**
 * @brief Check whether -d is a nonzero square mod one of PRIMES[i_from .. i_to - 1].
 *
 * For d >= FAST_D_MIN, this is exactly whether d has a type 0 witness at one
 * of these primes.
 */
static inline bool is_nonzero_square(uint64_t d, int i_from, int i_to)
{
    int r;
#pragma GCC unroll 64
    for (int i = i_from; i < i_to; ++i)
    {
        r = (int)(d % PRIMES[i]);
        if (r != 0 && NUM_ROOTS[i][r] > 0)
            return true;
    }
    return false;
}

/**
 * @brief Check whether d is type 0, i.e. has a type 0 witness at some prime of PRIMES.
 *
 * The type 0 witness at p is (p, |b|, c) with b^2 = -d mod p, b in (-p, p)
 * with the parity of d, and c = (b^2 + d) / 4p, provided that 0 < |b| < p < c.
 * It is then reduced, and primitive since p is prime and does not divide b.
 * Both roots of -d mod p give the same |b|.
 *
 * For d >= FAST_D_MIN, c > p always holds, see is_nonzero_square().
 *
 * @return true iff d has a type 0 witness.
 */
static inline bool has_type_0_witness(uint64_t d)
{
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        int64_t p = PRIMES[i];
        int r = (int)(d % p);
        if (r == 0 || NUM_ROOTS[i][r] == 0) // b would be 0 mod p, or no root
            continue;
        int64_t b = ROOTS[i][r][0];
        if (((b ^ d) & 1) != 0) // b and d don't have same parity
            b -= p;
        int64_t c = (b * b + (int64_t)d) / (4 * p);
        if (c > p)
            return true;
    }
    return false;
}

/**
 * @brief Witness of a d that is not type 0, by exhaustive search.
 *
 * Exhaustively searches reduced forms with 3a^2 < d for a primitive
 * asymmetric one.
 *
 * @param d Discriminant magnitude (form discriminant is -d).
 * @param w Set to the first witness found, if any.
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
static inline bool has_type_1_witness(uint64_t d, Form *w)
{
    // Largest a with 3a^2 < d: the floating point estimate can be off by one
    // for large d, so it is corrected with exact integer arithmetic
    uint64_t max_a = (uint64_t)sqrt((double)d / 3.0);
    while (max_a > 0 && 3 * max_a * max_a >= d)
        --max_a;
    while (3 * (max_a + 1) * (max_a + 1) < d)
        ++max_a;
    for (uint64_t a = 2; a <= max_a; ++a)
    {
        for (uint64_t b = 1; b < a; ++b)
        {
            uint64_t num = b * b + d;
            if (num % (4 * a) == 0)
            {
                uint64_t c = num / (4 * a);
                if (c > a && gcd_3(a, b, c) == 1)
                {
                    w->a = (int64_t)a;
                    w->b = (int64_t)b;
                    w->c = (int64_t)c;
                    return true;
                }
            }
        }
    }
    return false;
}

/**
 * @brief Write the num_bytes low bytes of x, little-endian.
 */
static void write_uint(FILE *f, uint64_t x, int num_bytes)
{
    for (int i = 0; i < num_bytes; ++i)
        fputc((int)((x >> (8 * i)) & 0xFF), f);
}

/**
 * @brief Write a record: d (64 bits), a (32 bits) and b (32 bits).
 */
static void write_record(FILE *f, uint64_t d, uint32_t a, uint32_t b)
{
    write_uint(f, d, 8);
    write_uint(f, a, 4);
    write_uint(f, b, 4);
}

/**
 * @brief Write the FS record (d, 0, 0), and report d on stdout.
 *
 * FS discriminants are rare: flush so the caller sees them right away instead
 * of when the (pipe) buffer fills up.
 */
static void write_fs_record(FILE *f, uint64_t d)
{
    write_record(f, d, 0, 0);
    printf("%" PRIu64 "\n", d);
    fflush(stdout);
}

/**
 * @brief Scan [d_start, d_end], for d < FAST_D_MIN.
 *
 * Checks every valid d for a type 0 witness.
 *
 * @param d_start Must be 0 or 3 mod 4.
 */
static void scan_small(FILE *f, uint64_t d_start, uint64_t d_end)
{
    Form w;
    for (uint64_t d = d_start; d <= d_end; d += (d % 4 == 3) ? 1 : 3)
    {
        if (has_type_0_witness(d))
            continue;
        if (has_type_1_witness(d, &w))
            write_record(f, d, (uint32_t)w.a, (uint32_t)w.b);
        else
            write_fs_record(f, d);
    }
}

/**
 * @brief Scan [d_start, d_end], for d >= FAST_D_MIN.
 *
 * Only visits the d that the wheel primes cannot rule out (any other d has a
 * type 0 witness at a wheel prime), and checks them against the remaining
 * primes.
 */
static void scan_large(FILE *f, uint64_t d_start, uint64_t d_end)
{
    Form w;
    for (uint64_t base = d_start - d_start % WHEEL_SIZE; base <= d_end; base += WHEEL_SIZE)
    {
        for (int k = 0; k < NUM_WHEEL_OFFSETS; ++k)
        {
            uint64_t d = base + WHEEL_OFFSETS[k];
            if (d < d_start)
                continue;
            if (d > d_end)
                return;
            if (is_nonzero_square(d, WHEEL_PRIMES, NUM_PRIMES))
                continue;
            if (has_type_1_witness(d, &w))
                write_record(f, d, (uint32_t)w.a, (uint32_t)w.b);
            else
                write_fs_record(f, d);
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc < 4)
    {
        fprintf(stderr, "Usage: %s <d_start> <d_end> <output>\n", argv[0]);
        return 1;
    }

    uint64_t d_min = strtoull(argv[1], NULL, 10);
    uint64_t d_max = strtoull(argv[2], NULL, 10);
    const char *output = argv[3];
    if (d_max > D_MAX_LIMIT)
    {
        fprintf(stderr, "d_end must be at most %" PRIu64 "\n", D_MAX_LIMIT);
        return 1;
    }

    FILE *f = fopen(output, "wb");
    if (f == NULL)
    {
        perror(output);
        return 1;
    }

    // Header: d_min, d_max (64 bits each) and NUM_PRIMES (8 bits). Then the
    // body: the type 1 and FS records in increasing order of d, and a trailer
    // of 128 set bits. All integers are unsigned, little-endian.
    write_uint(f, d_min, 8);
    write_uint(f, d_max, 8);
    write_uint(f, NUM_PRIMES, 1);

    // "round up" d_min to next valid discriminant magnitude > 0
    if (d_min == 0)
        d_min = 3;
    if (d_min % 4 == 1)
        d_min += 2;
    else if (d_min % 4 == 2)
        d_min += 1;

    if (d_min < FAST_D_MIN)
        scan_small(f, d_min, (d_max < FAST_D_MIN) ? d_max : FAST_D_MIN - 1);
    if (d_max >= FAST_D_MIN)
        scan_large(f, (d_min > FAST_D_MIN) ? d_min : FAST_D_MIN, d_max);

    write_record(f, UINT64_MAX, UINT32_MAX, UINT32_MAX); // trailer magic

    if (ferror(f) || fclose(f) != 0)
    {
        perror(output);
        return 1;
    }
    return 0;
}
