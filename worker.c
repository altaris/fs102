#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "forms.h"
#include "sieve_gpu.h"
#include "tables.h"

#if N_PRIMES > 255
#error "N_PRIMES is stored in 8 bits in the dataset header"
#endif

/**
 * The SIEVE_MASKS of the current block, rotated by its phase.
 *
 * In block N, which starts at base = N BLOCK_SIZE, the first candidate of a
 * wheel residue r is D = base + r. Its mask at the sieve prime p is
 *
 *      SIEVE_MASKS[p][D mod p]
 *
 * However, D mod p is expensive to compute if D is 128 bits long. However, note
 * that the expression above can be written as
 *
 *      SIEVE_MASKS[p][(b_p + r) mod p]
 *
 * where b_p = base mod p of the block acts like a "phase". Rather than adding
 * b_p for every residue, shift_sieve_masks() rotates each row by b_p.  then
 * SIEVE_MASKS_SHIFTED[p][r mod p] is the right mask. A worker run scans one
 * block, so the rows are rotated once per run, and copied to the GPU, see
 * sieve_gpu.cu.
 */
static uint64_t SIEVE_MASKS_SHIFTED[N_SIEVE_PRIMES][MAX_PRIME];

/**
 * @brief Rotate the sieve masks by the phase of the block that starts at base.
 *
 * Sets SIEVE_MASKS_SHIFTED[i][x] to SIEVE_MASKS[i][(x + b_p) mod p], with
 * b_p = base mod p, for each sieve prime p = PRIMES[N_WHEEL_PRIMES + i] and x in
 * [0, p), see SIEVE_MASKS_SHIFTED.
 */
static void shift_sieve_masks(uint128_t base)
{
    for (int i = 0; i < N_SIEVE_PRIMES; ++i)
    {
        const uint64_t p = PRIMES[N_WHEEL_PRIMES + i];
        const uint64_t b_p = (uint64_t)(base % p); // the phase
        for (uint64_t x = 0; x < p; ++x)
            SIEVE_MASKS_SHIFTED[i][x] = SIEVE_MASKS[i][(x + b_p) % p];
    }
}

/**
 * @brief Write the FS record (d, 0, 0), and report d on stdout, in hexadecimal.
 *
 * printf has no 128-bit conversion: d is printed as its high 64 bits, if any,
 * then its low 64 bits, padded to 16 hexadecimal digits. FS discriminants are
 * rare: flush so the caller sees them right away instead of when the (pipe)
 * buffer fills up.
 */
static void write_fs_record(FILE *f, uint128_t d)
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
static bool check_constructively(FILE *f, uint128_t d)
{
    Form w;
    if (has_type_a_witness(d, &w) || has_type_e_witness(d, &w))
    {
        dataset_write_record(f, d, w.a, w.b);
        return false;
    }
    write_fs_record(f, d);
    return true;
}

/**
 * @brief Check the values q^2 d, and so on, above the FS value d, up to
 * D_MAX, for the q^2 in CLIMB_SQUARES.
 *
 * The wheels skip the type F_q values, which are not FS as soon as d / q^2 is
 * not: type F_2 (d = 0, 12 mod 16), and type F_3 (d = 0 mod 9) if 9 is a wheel
 * factor. The other p^2 wheel factors, p >= 5, need no climbing: a type F_+
 * value above 4 p^4 has a witness (p^2, p m, c) of its own. So
 * when d is FS, the q^2 d have to be checked directly, and so on from each of
 * them that is FS: a value that is not FS ends its branch. A value below
 * LARGE_D_MIN is not skipped, so scan_small() checks it directly instead, and
 * climbs from it.
 *
 * To check each value once, a skipped value comes from its parent: its
 * quotient by the largest q^2 of CLIMB_SQUARES such that it has type F_q. So
 * q^2 d comes from d only if no larger q'^2 of CLIMB_SQUARES divides d
 * (otherwise it comes from q^2 d / q'^2). Since 4d is always type F_2, and
 * q^2 d type F_q for odd q, this is the only condition. CLIMB_SQUARES is in
 * decreasing order, so the larger q'^2 are the ones before q^2. The recursion
 * is less than log_4(D_MAX) < 55 deep.
 *
 * The records go to f with the others, so that a dataset file holds the
 * records of the d whose root is in its range, not in increasing order (the
 * root of d being the first of d, its parent, its parent's parent, ... that is
 * not skipped).
 */
static void climb_chains(FILE *f, uint128_t d)
{
    for (int i = 0; i < N_CLIMB_SQUARES; ++i)
    {
        if (i > 0 && d % CLIMB_SQUARES[i - 1] == 0)
            return; // so are the next ones: q^2 d comes from q^2 d / q'^2
        const uint64_t u = CLIMB_SQUARES[i];
        if (d <= D_MAX / u // u d <= D_MAX, without overflow
            && u * d >= LARGE_D_MIN && check_constructively(f, u * d))
            climb_chains(f, u * d);
    }
}

/**
 * @brief Scan [d_start, d_end], for d < LARGE_D_MIN.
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
 * d is known to be a discriminant, not type F_q, and not type A_p for p = 2
 * or any of PRIMES: searches for a type E witness, and records it, or the FS
 * record if there is none.
 */
static void check_large(FILE *f, uint128_t d)
{
    Form w;
    if (has_type_e_witness(d, &w))
        dataset_write_record(f, d, w.a, w.b);
    else
    {
        write_fs_record(f, d);
        climb_chains(f, d);
    }
}

/**
 * @brief Decide the candidates of the residue r of a block that survived the
 *        sieve, one per set bit of bits.
 */
static void check_survivors(FILE *f, uint64_t block, uint64_t r, uint64_t bits)
{
    const uint128_t d = (uint128_t)block * BLOCK_SIZE + r;
    while (bits)
    {
        // if bits = 0b101000 then __builtin_ctzll(bits) is 3,
        // and we'll check d + 3 * WHEEL_MODULUS
        check_large(f, d + (uint128_t)__builtin_ctzll(bits) * WHEEL_MODULUS);
        bits &= bits - 1;
        // clear the lowest set bit, so bits = 0b100000 now
    }
}

#if BLOCK_N_PERIODS != 64
#error "scan_large() sieves the periods of a block in a 64-bit word"
#endif

/**
 * @brief Scan the large d of the block [base, base + BLOCK_SIZE - 1].
 *
 * Only visits the d that the wheels cannot rule out (any other d has a type A
 * witness at 2 or at a wheel prime, or is type F_q, see make_tables.py). For
 * each residue r of the combined wheel, the GPU sieves the 64 candidates
 * base + r + k WHEEL_MODULUS of the block at once, see sieve_gpu.cu, and the
 * survivors are decided here with check_large(), in the order of the residues
 * in the loops over the lifted suspicious residues (see tables.h). The GPU
 * only sees the r < WHEEL_MODULUS, and only the survivors are computed in 128
 * bits.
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
    size_t count;
    Survivor *survivors = gpu_sieve_block(&SIEVE_MASKS_SHIFTED[0][0], r_low, &count);
    for (size_t i = 0; i < count; ++i)
        check_survivors(f, block, survivors[i].r, survivors[i].bits);
    free(survivors);
}

int main(int argc, char *argv[])
{
    // The last block that ends at or below D_MAX
    const uint64_t max_block = (uint64_t)((D_MAX + 1) / BLOCK_SIZE - 1);
    if (argc != 3)
    {
        fprintf(stderr, "Usage: %s <block> <output>\n", argv[0]);
        fprintf(stderr, "  Scans block N, i.e. [N B, (N + 1) B - 1] with B = 64 * %" PRIu64 ", for N <= %" PRIu64 "\n",
                WHEEL_MODULUS, max_block);
        return 1;
    }

    char *end;
    uint64_t block = strtoull(argv[1], &end, 10);
    if (*argv[1] == '\0' || *end != '\0' || block > max_block)
    {
        fprintf(stderr, "The block must be an integer in [0, %" PRIu64 "]\n", max_block);
        return 1;
    }

    const char *output = argv[2];
    FILE *f = fopen(output, "wb");
    if (f == NULL)
    {
        perror(output);
        return 1;
    }

    dataset_write_header(f, WHEEL_MODULUS, block, N_PRIMES);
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
