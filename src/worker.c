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
 * @brief Check whether d has a type P witness at one of PRIMES[i_from .. i_to - 1].
 *
 * Only valid for d >= FAST_D_MIN, where it reduces to whether -d is a nonzero
 * square mod one of these primes; has_type_p_witness() works for every d. Kept
 * here rather than in forms.c so that it is inlined in the hot loop of
 * scan_large(), with each PRIMES[i] a compile-time constant.
 *
 * Each prime rules d out with probability about 1/2, so branching on every
 * prime is mispredicted half the time: the primes are checked branch-free in
 * groups of SQUARE_GROUP instead, with one branch per group. -r is a nonzero
 * square mod p iff NUM_ROOTS[i][r] = 2, since r = 0 has the single root 0.
 */
#define SQUARE_GROUP 4
static inline bool has_type_p_witness_fast(uint64_t d, int i_from, int i_to)
{
#pragma GCC unroll 64
    for (int i = i_from; i < i_to; i += SQUARE_GROUP)
    {
        int hit = 0;
#pragma GCC unroll 64
        for (int j = i; j < i + SQUARE_GROUP && j < i_to; ++j)
            hit |= NUM_ROOTS[j][d % PRIMES[j]] & 2;
        if (hit)
            return true;
    }
    return false;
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
 * @brief Check the values 4^a 9^b d above the FS value d, up to D_MAX_LIMIT.
 *
 * The wheel skips the type C2 and type C3 values, which are not FS as soon as
 * their quarter, resp. ninth, is not. So when d is FS, 9d and 4d have to be
 * checked directly, and so on from each of them that is FS: a value that is
 * not FS ends its branch. A value below FAST_D_MIN is not skipped, so
 * scan_small() checks it directly instead, and climbs from it.
 *
 * To check each value once, a skipped value comes from its parent: its ninth
 * if 9 divides it, else its quarter. So 9d comes from d, and 4d only if 9 does
 * not divide d (otherwise it comes from 4d / 9). The recursion is at most
 * log_4(D_MAX_LIMIT) < 32 deep.
 *
 * The records go to f with the others, so that a dataset file holds the
 * records of the d whose root is in its range, not in increasing order (the
 * root of d being the first of d, its parent, its parent's parent, ... that is
 * not skipped).
 */
static void climb_chains(FILE *f, uint64_t d)
{
    // 9d <= D_MAX_LIMIT, without overflow
    if (d <= D_MAX_LIMIT / 9 && 9 * d >= FAST_D_MIN && check_constructively(f, 9 * d))
        climb_chains(f, 9 * d);
    // 4d <= D_MAX_LIMIT, without overflow
    if (d % 9 != 0 && d <= D_MAX_LIMIT / 4 && 4 * d >= FAST_D_MIN && check_constructively(f, 4 * d))
        climb_chains(f, 4 * d);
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
 * @brief Scan [d_start, d_end], for d >= FAST_D_MIN.
 *
 * Only visits the d that the wheel cannot rule out (any other d has a type P
 * witness at 2 or at a wheel prime, or is type C2: d = 0, 12 mod 16, or type
 * C3: d = 0 mod 9, see make_tables.py),
 * and checks them against the filter primes, then the remaining primes.
 */
static void scan_large(FILE *f, uint64_t d_start, uint64_t d_end)
{
    Form w;
    uint64_t r;
    for (uint64_t base = d_start - d_start % WHEEL_SIZE; base <= d_end; base += WHEEL_SIZE)
    {
        uint64_t d = base + WHEEL_FIRST;
        for (int k = 0; k < NUM_WHEEL_OFFSETS; d += WHEEL_GAPS[k], ++k)
        {
            if (d < d_start)
                continue;
            if (d > d_end)
                return;
            r = d % FILTER_M;
            if ((FILTER_BITS[r / 64] >> (r % 64)) & 1)
                continue;
            if (has_type_p_witness_fast(d, WHEEL_PRIMES + FILTER_PRIMES, NUM_PRIMES))
                continue;
            if (has_type_e_witness(d, &w))
                dataset_write_record(f, d, (uint32_t)w.a, (uint32_t)w.b);
            else
            {
                write_fs_record(f, d);
                climb_chains(f, d);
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
