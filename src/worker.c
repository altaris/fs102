#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "forms.h"
#include "tables.h"

#if NUM_PRIMES > 255
#error "NUM_PRIMES is stored in 8 bits in the dataset header"
#endif

/**
 * @brief Sieve the candidates d + k WHEEL_SIZE of bits with the sieve primes.
 *
 * Bit k of bits stands for the candidate d + k WHEEL_SIZE, for k in [0, 64).
 * Clears the bits of the candidates that have a type P witness at one of the
 * sieve primes, PRIMES[WHEEL_PRIMES ..], see SIEVE_MASKS in tables.h. Only
 * valid for candidates >= FAST_D_MIN. Kept here rather than in forms.c so
 * that it is inlined in the hot loop of scan_large(), with each PRIMES[i] a
 * compile-time constant.
 *
 * Each prime clears about half of the bits, so the word is usually 0 after a
 * few primes, but branching on it after every prime would be mispredicted
 * often: the primes are applied branch-free in groups of SIEVE_GROUP
 * instead, with one branch per group.
 *
 * @return The remaining bits.
 */
#define SIEVE_GROUP 4
static inline uint64_t sieve(uint64_t d, uint64_t bits)
{
#pragma GCC unroll 64
    for (int j = 0; j < NUM_SIEVE_PRIMES; j += SIEVE_GROUP)
    {
#pragma GCC unroll 64
        for (int i = j; i < j + SIEVE_GROUP && i < NUM_SIEVE_PRIMES; ++i)
            bits &= SIEVE_MASKS[i][d % PRIMES[WHEEL_PRIMES + i]];
        if (!bits)
            return 0;
    }
    return bits;
}

/**
 * @brief Write the FS record (d, 0, 0), and report d on stdout.
 *
 * FS discriminants are rare: flush so the caller sees them right away instead
 * of when the (pipe) buffer fills up.
 */
static void write_fs_record(FILE *f, uint64_t d)
{
    dataset_write_record(f, d, 0, 0);
    printf("%" PRIu64 "\n", d);
    fflush(stdout);
}

/**
 * @brief Decide d with the type P and type E searches, and record the result.
 *
 * Records the type P witness if there is one, else the type E witness if there
 * is one, else the FS record (d, 0, 0). Used where d is checked directly rather
 * than through the wheel: for small d, and when climbing a chain.
 *
 * @return true iff d is FS.
 */
static bool check_constructively(FILE *f, uint64_t d)
{
    Form w;
    if (has_type_p_witness(d, &w) || has_type_e_witness(d, &w))
    {
        dataset_write_record(f, d, (uint32_t)w.a, (uint32_t)w.b);
        return false;
    }
    write_fs_record(f, d);
    return true;
}

/**
 * @brief Check the values q^2 d, and so on, above the FS value d, up to
 * D_MAX_LIMIT, for the q^2 in CLIMB_SQUARES.
 *
 * The wheels skip the type Cq values, which are not FS as soon as d / q^2 is
 * not: type C2 (d = 0, 12 mod 16), and type Cq for each q^2 wheel factor. So
 * when d is FS, the q^2 d have to be checked directly, and so on from each of
 * them that is FS: a value that is not FS ends its branch. A value below
 * FAST_D_MIN is not skipped, so scan_small() checks it directly instead, and
 * climbs from it.
 *
 * To check each value once, a skipped value comes from its parent: its
 * quotient by the largest q^2 of CLIMB_SQUARES such that it has type Cq. So
 * q^2 d comes from d only if no larger q'^2 of CLIMB_SQUARES divides d
 * (otherwise it comes from q^2 d / q'^2). Since 4d is always type C2, and
 * q^2 d type Cq for odd q, this is the only condition. CLIMB_SQUARES is in
 * decreasing order, so the larger q'^2 are the ones before q^2. The recursion
 * is at most log_4(D_MAX_LIMIT) < 32 deep.
 *
 * The records go to f with the others, so that a dataset file holds the
 * records of the d whose root is in its range, not in increasing order (the
 * root of d being the first of d, its parent, its parent's parent, ... that is
 * not skipped).
 */
static void climb_chains(FILE *f, uint64_t d)
{
    for (int i = 0; i < NUM_CLIMB_SQUARES; ++i)
    {
        if (i > 0 && d % CLIMB_SQUARES[i - 1] == 0)
            return; // so are the next ones: q^2 d comes from q^2 d / q'^2
        uint64_t u = CLIMB_SQUARES[i];
        if (
            d <= D_MAX_LIMIT / u  // u d <= D_MAX_LIMIT, without overflow
            && u * d >= FAST_D_MIN
            && check_constructively(f, u * d)
        )
            climb_chains(f, u * d);
    }
}

/**
 * @brief Scan [d_start, d_end], for d < FAST_D_MIN.
 *
 * Checks every valid d constructively, recording its witness or FS record.
 *
 * @param d_start Must be 0 or 3 mod 4.
 */
static void scan_small(FILE *f, uint64_t d_start, uint64_t d_end)
{
    for (uint64_t d = d_start; d <= d_end; d += (d % 4 == 3) ? 1 : 3)
        if (check_constructively(f, d))
            climb_chains(f, d);
}

/**
 * @brief Decide a d that survived the wheels and the sieve, and record it.
 *
 * d is known to be a discriminant, not type Cq, and not type P at 2 or at any
 * of PRIMES: searches for a type E witness, and records it, or the FS record
 * if there is none.
 */
static void check_large(FILE *f, uint64_t d)
{
    Form w;
    if (has_type_e_witness(d, &w))
        dataset_write_record(f, d, (uint32_t)w.a, (uint32_t)w.b);
    else
    {
        write_fs_record(f, d);
        climb_chains(f, d);
    }
}

#if NUM_WHEELS != 3
#error "scan_large() expects 3 wheels"
#endif

/**
 * @brief Return the bits k in [0, 64) with d_start <= d + k WHEEL_SIZE <= d_end.
 *
 * These k form an interval, so the result is a run of consecutive bits.
 */
static uint64_t range_bits(uint64_t d, uint64_t d_start, uint64_t d_end)
{
    if (d > d_end)
        return 0;
    uint64_t k_lo = (d >= d_start) ? 0 : (d_start - d + WHEEL_SIZE - 1) / WHEEL_SIZE;
    uint64_t k_hi = (d_end - d) / WHEEL_SIZE;
    if (k_hi > 63)
        k_hi = 63;
    if (k_lo > k_hi)
        return 0;
    return (~UINT64_C(0) >> (63 - k_hi)) & (~UINT64_C(0) << k_lo);
}

/**
 * @brief Scan [d_start, d_end], for d >= FAST_D_MIN.
 *
 * Only visits the d that the wheels cannot rule out (any other d has a type P
 * witness at 2 or at a wheel prime, or is type Cq, see make_tables.py). Goes
 * through blocks of BLOCK_SIZE = 64 WHEEL_SIZE: for each residue r of the
 * combined wheel, it sieves the 64 candidates base + r + k WHEEL_SIZE of the
 * block at once, see sieve(), and decides the survivors with check_large().
 * Within each block, the residues are visited in no particular order: each
 * tuple of wheel terms gives one, see tables.h. The partial sums stay below
 * WHEEL_SIZE, with 2 * WHEEL_SIZE < 2^64.
 *
 * Only the first and the last blocks can stick out of [d_start, d_end], and
 * their candidates out of it are masked out.
 */
static void scan_large(FILE *f, uint64_t d_start, uint64_t d_end)
{
    for (uint64_t base = d_start - d_start % BLOCK_SIZE; base <= d_end; base += BLOCK_SIZE)
    {
        bool partial = base < d_start || d_end - base < BLOCK_SIZE - 1;
        for (int i0 = 0; i0 < NUM_WHEEL_TERMS_0; ++i0)
        {
            uint64_t s0 = WHEEL_TERMS_0[i0];
            for (int i1 = 0; i1 < NUM_WHEEL_TERMS_1; ++i1)
            {
                uint64_t s1 = s0 + WHEEL_TERMS_1[i1];
                if (s1 >= WHEEL_SIZE)
                    s1 -= WHEEL_SIZE;
                for (int i2 = 0; i2 < NUM_WHEEL_TERMS_2; ++i2)
                {
                    uint64_t r = s1 + WHEEL_TERMS_2[i2];
                    if (r >= WHEEL_SIZE)
                        r -= WHEEL_SIZE;
                    uint64_t d = base + r;
                    uint64_t bits = partial ? range_bits(d, d_start, d_end) : ~UINT64_C(0);
                    bits = sieve(d, bits);
                    while (bits)
                    {
                        // if bits = 0b101000 then __builtin_ctzll(bits) is 3,
                        // and we'll check d + 3 * WHEEL_SIZE
                        check_large(f, d + (uint64_t)__builtin_ctzll(bits) * WHEEL_SIZE);
                        bits &= bits - 1;
                        // clear the lowest set bit, so bits = 0b100000 now
                    }
                }
            }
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
    if (d_max > D_MAX_LIMIT)
    {
        fprintf(stderr, "d_end must be at most %" PRIu64 "\n", D_MAX_LIMIT);
        return 1;
    }
    // scan_large() can have numbers up to d_max + BLOCK_SIZE
    if (d_max > UINT64_MAX - BLOCK_SIZE)
    {
        fprintf(stderr, "d_end must be at most %" PRIu64 " with these wheels\n", UINT64_MAX - BLOCK_SIZE);
        return 1;
    }

    const char *output = argv[3];
    FILE *f = fopen(output, "wb");
    if (f == NULL)
    {
        perror(output);
        return 1;
    }

    // The records are written as they are found, see dataset.h for the file
    // layout
    dataset_write_header(f, d_min, d_max, NUM_PRIMES);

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

    dataset_write_trailer(f);

    if (ferror(f) || fclose(f) != 0)
    {
        perror(output);
        return 1;
    }
    return 0;
}
