#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "forms.h"
#include "sieve_gpu.h"
#include "tables.h"

#if N_SIEVE_PRIMES > 255
#error "N_SIEVE_PRIMES is stored in 8 bits in the dataset header"
#endif

#if BLOCK_N_PERIODS % 128 != 0
#error "sieve_kernel() loads the masks of a block 128 bits at a time"
#endif

/**
 * The SIEVE_MASKS of the current block, rotated by its phase.
 *
 * In block N, which starts at base = N * BLOCK_SIZE, the first discriminant
 * with wheel residue r is D = base + r. Its mask at the sieve prime p is
 *
 *      SIEVE_MASKS[p][D mod p]
 *
 * However, D mod p is expensive to compute if D is 128 bits long and we don't
 * want to do this all the time. Note that the expression above can be written
 * as
 *
 *      SIEVE_MASKS[p][(b_p + r) mod p]
 *
 * where b_p = base mod p is a residue that acts like a "phase".
 *
 * Rather than adding b_p for every residue, shift_sieve_masks() rotates each
 * row by b_p. So
 *
 *      SIEVE_MASKS_SHIFTED[p][r mod p]
 *      = SIEVE_MASKS[p][(b_p + r) mod p]
 *      = SIEVE_MASKS[p][D mod p]
 *
 * as desired. Furthermore, r mod p is 64 bits arithmetic, which is
 * comparatively cheaper.
 */
static uint64_t SIEVE_MASKS_SHIFTED[N_SIEVE_PRIMES][MAX_PRIME][N_MASK_WORDS];

/**
 * @brief Rotate the sieve masks by the phase of the block that starts at base.
 *
 * Sets SIEVE_MASKS_SHIFTED[i][x] to SIEVE_MASKS[i][(x + b_p) mod p], for each
 * sieve prime p = PRIMES[N_WHEEL_PRIMES + i] and x in [0, p), where b_p = base
 * mod p is the phase. See SIEVE_MASKS_SHIFTED.
 */
static void shift_sieve_masks(uint128_t base)
{
    for (int i = 0; i < N_SIEVE_PRIMES; ++i)
    {
        const uint64_t p = PRIMES[N_WHEEL_PRIMES + i];
        const uint64_t b_p = (uint64_t)(base % p); // the phase
        for (uint64_t x = 0; x < p; ++x)
            for (int w = 0; w < N_MASK_WORDS; ++w)
                SIEVE_MASKS_SHIFTED[i][x][w] = SIEVE_MASKS[i][(x + b_p) % p][w];
    }
}

/**
 * @brief Write the FS record (d, 0, 0), then report d on stdout in hexadecimal.
 *
 * FS discriminants are rare, and the orchestrator reads them line by line from
 * a pipe: stdout is flushed so that each one shows up right away, instead of
 * when the pipe buffer fills up.
 */
static void write_fs_record_and_print(FILE *f, uint128_t d)
{
    dataset_write_record(f, d, 0, 0);
    uint64_t high = (uint64_t)(d >> 64), low = (uint64_t)d;
    if (high > 0)
        printf("%" PRIx64 "%016" PRIx64 "\n", high, low);
    else
        printf("%" PRIx64 "\n", low);
    fflush(stdout);
}

/**
 * @brief Decide d with the type A and type E searches, and record the result.
 *
 * Records the type A witness if there is one, else the type E witness if there
 * is one, else the FS record (d, 0, 0). Used where d is checked directly rather
 * than through the wheel: for small d, and when climbing a chain.
 *
 * @return true iff d is FS.
 */
static bool check_constructively_small(FILE *f, uint128_t d)
{
    Form w;
    if (has_type_a_witness(d, &w) || has_type_e_witness(d, &w))
    {
        dataset_write_record(f, d, w.a, w.b);
        return false;
    }
    write_fs_record_and_print(f, d);
    return true;
}

/**
 * @brief Check the values q^2 d, and so on, above the FS value d, up to D_MAX,
 * for the q^2 in CLIMB_SQUARES.
 */
static void climb_chains(FILE *f, uint128_t d)
{
    for (int i = 0; i < N_CLIMB_SQUARES; ++i)
    {
        if (i > 0 && d % CLIMB_SQUARES[i - 1] == 0)
            return;
        const uint64_t u = CLIMB_SQUARES[i];
        if (d <= D_MAX / u                           // u * d doesn't overflow
            && u * d >= LARGE_D_MIN                  // u * d is a large discr.
            && check_constructively_small(f, u * d)  // u * d is FS
        )
            climb_chains(f, u * d);
    }
}

/**
 * @brief Decide a d that survived the wheels and the sieve, and record it.
 *
 * d is known to be a discriminant, not type F_q, and not type A_p for p = 2
 * or any of PRIMES: searches for a type E witness, and records it, or the FS
 * record if there is none.
 */
static void check_constructively_large(FILE *f, uint128_t d)
{
    Form w;
    if (has_type_e_witness(d, &w))
        dataset_write_record(f, d, w.a, w.b);
    else
    {
        write_fs_record_and_print(f, d);
        climb_chains(f, d);
    }
}

/**
 * @brief Decide the candidates of the residue r of a block that survived the
 *        sieve, one per set bit of bits: bit k of bits[w] is the candidate
 *        64 w + k.
 */
static void check_sieve_survivors(FILE *f, uint64_t block, uint64_t r, const uint64_t bits[N_MASK_WORDS])
{
    for (int w = 0; w < N_MASK_WORDS; ++w)
    {
        const uint128_t d = (uint128_t)block * BLOCK_SIZE + r + (uint128_t)(64 * w) * WHEEL_MODULUS;
        uint64_t word = bits[w];
        while (word)
        {
            // if word = 101000 then __builtin_ctzll(word) is 3,
            // and we'll check e = d + 3 * WHEEL_MODULUS
            const uint128_t e = d + (uint128_t)__builtin_ctzll(word) * WHEEL_MODULUS;
            check_constructively_large(f, e);
            word &= word - 1; // clear the lowest set bit, so word = 100000 now
        }
    }
}

/**
 * @brief Scan [d_start, d_end], for d < LARGE_D_MIN.
 *
 * Checks every valid d constructively, recording its witness or FS record.
 * When an FSD is discovered, climbing is performed immediately.
 *
 * @param d_start Must be 0 or 3 mod 4.
 */
static void scan_small(FILE *f, uint64_t d_start, uint64_t d_end)
{
    for (uint64_t d = d_start; d <= d_end; d += (d % 4 == 3) ? 1 : 3)
        if (check_constructively_small(f, d))
            climb_chains(f, d);
}

/**
 * @brief Scan the large d of the block [base, base + BLOCK_SIZE - 1].
 *
 * Only visits the d that the wheels cannot rule out (any other d has a type A
 * witness at 2 or at a wheel prime, or is type F_q, see make_tables.py). For
 * each residue r of the combined wheel, the GPU sieves the BLOCK_N_PERIODS
 * candidates base + r + k WHEEL_MODULUS of the block at once, see
 * sieve_gpu.cu, and the survivors are decided here with
 * check_constructively_large(), in the order of the residues in the loops over
 * the lifted suspicious residues (see tables.h). The GPU only sees the r < WHEEL_MODULUS, and only the survivors
 * are computed in 128 bits.
 *
 * In block 0, the d < LARGE_D_MIN are left to scan_small(): since
 * WHEEL_MODULUS > LARGE_D_MIN, they are among the k = 0 candidates
 * base + r = r.
 *
 * @param block The index N of the block, which starts at base = N BLOCK_SIZE.
 */
static void scan_large(FILE *f, uint64_t block)
{
    shift_sieve_masks((uint128_t)block * BLOCK_SIZE);
    const uint64_t r_low = (block == 0) ? LARGE_D_MIN : 0;
    size_t n_survivors;
    Survivor *survivors = sieve_block(&SIEVE_MASKS_SHIFTED[0][0][0], r_low, &n_survivors);
    for (size_t i = 0; i < n_survivors; ++i)
        check_sieve_survivors(f, block, survivors[i].r, survivors[i].bits);
    free(survivors);
}

int main(int argc, char *argv[])
{
    if (argc != 3)
    {
        fprintf(stderr, "Usage: %s <block> <output>\n", argv[0]);
        fprintf(stderr,
                "  Scans block N, i.e. [N B, (N + 1) B - 1] with B = %d * %" PRIu64 ", for N <= %" PRIu64 "\n",
                BLOCK_N_PERIODS, WHEEL_MODULUS, BLOCK_INDEX_MAX);
        return 1;
    }

    char *end;
    uint64_t block = strtoull(argv[1], &end, 10);
    if (*argv[1] == '\0' || *end != '\0' || block > BLOCK_INDEX_MAX)
    {
        fprintf(stderr, "The block must be an integer in [0, %" PRIu64 "]\n", BLOCK_INDEX_MAX);
        return 1;
    }

    const char *output = argv[2];
    FILE *f = fopen(output, "wb");
    if (f == NULL)
    {
        perror(output);
        return 1;
    }

    dataset_write_header(f, WHEEL_MODULUS, BLOCK_N_PERIODS, N_SIEVE_PRIMES);
    if (block == 0)
        scan_small(f, 3, LARGE_D_MIN - 1);
    scan_large(f, block);

    if (ferror(f) || fclose(f) != 0)
    {
        perror(output);
        return 1;
    }
    return 0;
}
