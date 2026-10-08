#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "dataset.h"
#include "forms.h"
#include "tables.h"

#if NUM_PRIMES > 255
#error "NUM_PRIMES is stored in 8 bits in the dataset header"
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
 * block, so the rows are rotated once per run.
 */
static uint64_t SIEVE_MASKS_SHIFTED[NUM_SIEVE_PRIMES][MAX_PRIME];

/**
 * @brief Sieve the candidates base + r + k WHEEL_SIZE of bits with the sieve
 *        primes.
 *
 * Bit k of bits stands for the candidate base + r + k WHEEL_SIZE, for k in
 * [0, 64), where base is the start of the block and r < WHEEL_SIZE a wheel
 * residue. Clears the bits of the candidates that have a type P witness at one
 * of the sieve primes, PRIMES[WHEEL_PRIMES ..], see SIEVE_MASKS in tables.h.
 * Only valid for candidates >= FAST_D_MIN. Kept here rather than in forms.c so
 * that it is inlined in the hot loop of worker_scan_row(), with each PRIMES[i]
 * a compile-time constant.
 *
 * The candidates are beyond 64 bits, but the masks are looked up in
 * SIEVE_MASKS_SHIFTED by r mod p alone, so the loop only uses 64-bit
 * arithmetic.
 *
 * Each prime clears about half of the bits, so the word is usually 0 after a
 * few primes, but branching on it after every prime would be mispredicted
 * often: the primes are applied branch-free in groups of SIEVE_GROUP
 * instead, with one branch per group.
 *
 * @return The remaining bits.
 */
#define SIEVE_GROUP 4
static inline uint64_t sieve(uint64_t r, uint64_t bits)
{
#pragma GCC unroll 64
    for (int j = 0; j < NUM_SIEVE_PRIMES; j += SIEVE_GROUP)
    {
#pragma GCC unroll 64
        for (int i = j; i < j + SIEVE_GROUP && i < NUM_SIEVE_PRIMES; ++i)
            bits &= SIEVE_MASKS_SHIFTED[i][r % PRIMES[WHEEL_PRIMES + i]];
        if (!bits)
            return 0;
    }
    return bits;
}

/**
 * @brief Rotate the sieve masks by the phase of the block that starts at base.
 *
 * Sets SIEVE_MASKS_SHIFTED[i][x] to SIEVE_MASKS[i][(x + b_p) mod p], with
 * b_p = base mod p, for each sieve prime p = PRIMES[WHEEL_PRIMES + i] and x in
 * [0, p), see SIEVE_MASKS_SHIFTED.
 */
static void shift_sieve_masks(uint128_t base)
{
    for (int i = 0; i < NUM_SIEVE_PRIMES; ++i)
    {
        const uint64_t p = PRIMES[WHEEL_PRIMES + i];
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
 * @brief Decide d with the type P and type E searches, and record the result.
 *
 * Records the type P witness if there is one, else the type E witness if there
 * is one, else the FS record (d, 0, 0). Used where d is checked directly rather
 * than through the wheel: for small d, and when climbing a chain.
 *
 * @return true iff d is FS.
 */
static bool check_constructively(FILE *f, uint128_t d)
{
    Form w;
    if (has_type_p_witness(d, &w) || has_type_e_witness(d, &w))
    {
        dataset_write_record(f, d, w.a, w.b);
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
static void climb_chains(FILE *f, uint128_t d)
{
    for (int i = 0; i < NUM_CLIMB_SQUARES; ++i)
    {
        if (i > 0 && d % CLIMB_SQUARES[i - 1] == 0)
            return; // so are the next ones: q^2 d comes from q^2 d / q'^2
        const uint64_t u = CLIMB_SQUARES[i];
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
 *
 * Kept out of the hot loop of worker_scan_row() (noinline), so that the
 * 128-bit start of the block is only computed here, for the rare survivors.
 */
__attribute__((noinline)) static void check_survivors(FILE *f, uint64_t block, uint64_t r, uint64_t bits)
{
    const uint128_t d = (uint128_t)block * BLOCK_SIZE + r;
    while (bits)
    {
        // if bits = 0b101000 then __builtin_ctzll(bits) is 3,
        // and we'll check d + 3 * WHEEL_SIZE
        check_large(f, d + (uint128_t)__builtin_ctzll(bits) * WHEEL_SIZE);
        bits &= bits - 1;
        // clear the lowest set bit, so bits = 0b100000 now
    }
}

#if NUM_WHEELS != 4
#error "worker_scan_row() expects 4 wheels"
#endif

#if BLOCK_PERIODS != 64
#error "worker_scan_row() sieves the periods of a block in a 64-bit word"
#endif

/**
 * The block being scanned, and its dataset file, between worker_begin() and
 * worker_end(): worker.py scans one block per process.
 */
static uint64_t BLOCK;
static FILE *OUTPUT;

/**
 * @brief The last block that ends at or below D_MAX_LIMIT.
 */
uint64_t worker_max_block(void)
{
    return (uint64_t)((D_MAX_LIMIT + 1) / BLOCK_SIZE - 1);
}

/**
 * @brief The size of the combined wheel of tables.h, for worker.py to check
 *        that its tables.npz agrees.
 */
uint64_t worker_wheel_size(void)
{
    return WHEEL_SIZE;
}

/**
 * @brief Start the scan of block N, which starts at base = N BLOCK_SIZE.
 *
 * Opens the dataset file output, writes its header, rotates the sieve masks
 * by the phase of the block, and in block 0, scans the d < FAST_D_MIN, see
 * scan_small(). The large d are then scanned by worker_scan_row(), and the
 * scan ends with worker_end().
 *
 * @return 0, or -1 if the block is out of range or output cannot be opened.
 */
int worker_begin(uint64_t block, const char *output)
{
    if (block > worker_max_block())
    {
        fprintf(stderr, "The block must be an integer in [0, %" PRIu64 "]\n", worker_max_block());
        return -1;
    }
    OUTPUT = fopen(output, "wb");
    if (OUTPUT == NULL)
    {
        perror(output);
        return -1;
    }
    BLOCK = block;
    dataset_write_header(OUTPUT, WHEEL_SIZE, block, NUM_PRIMES);
    shift_sieve_masks((uint128_t)block * BLOCK_SIZE);
    if (block == 0)
        scan_small(OUTPUT, 3, FAST_D_MIN - 1);
    return 0;
}

/**
 * @brief Scan the large d of the row (i0, i1, i2) of the block.
 *
 * The residues of the combined wheel are the sums r = WHEEL_TERMS_0[i0] +
 * WHEEL_TERMS_1[i1] + WHEEL_TERMS_2[i2] + WHEEL_TERMS_3[i3] mod WHEEL_SIZE,
 * see tables.h, and a row is the NUM_WHEEL_TERMS_3 residues with the same
 * (i0, i1, i2). Only visits the d that the wheels cannot rule out (any other d
 * has a type P witness at 2 or at a wheel prime, or is type Cq, see
 * make_tables.py). For each residue r of the row, it sieves the 64 candidates
 * base + r + k WHEEL_SIZE of the block at once, see sieve(), and decides the
 * survivors with check_large(). The partial sums stay below WHEEL_SIZE, with
 * 2 * WHEEL_SIZE < 2^64, and only the survivors of the sieve are computed in
 * 128 bits.
 *
 * worker.py only calls it on the rows where the GPU sieve finds a survivor,
 * in increasing order of (i0, i1, i2): a row without one writes nothing.
 *
 * In block 0, the d < FAST_D_MIN are left to scan_small(): since WHEEL_SIZE >
 * FAST_D_MIN, they are among the k = 0 candidates base + r = r.
 */
void worker_scan_row(int i0, int i1, int i2)
{
    const uint64_t r_low = (BLOCK == 0) ? FAST_D_MIN : 0;
    uint64_t s = WHEEL_TERMS_0[i0] + WHEEL_TERMS_1[i1];
    if (s >= WHEEL_SIZE)
        s -= WHEEL_SIZE;
    s += WHEEL_TERMS_2[i2];
    if (s >= WHEEL_SIZE)
        s -= WHEEL_SIZE;
    for (int i3 = 0; i3 < NUM_WHEEL_TERMS_3; ++i3)
    {
        uint64_t r = s + WHEEL_TERMS_3[i3];
        if (r >= WHEEL_SIZE)
            r -= WHEEL_SIZE;
        uint64_t bits = sieve(r, (r < r_low) ? ~UINT64_C(1) : ~UINT64_C(0));
        if (bits)
            check_survivors(OUTPUT, BLOCK, r, bits);
    }
}

/**
 * @brief End the scan of the block: write the trailer, and close the file.
 *
 * @return 0, or -1 on a write error.
 */
int worker_end(void)
{
    dataset_write_trailer(OUTPUT);
    if (ferror(OUTPUT) || fclose(OUTPUT) != 0)
    {
        perror("worker_end");
        return -1;
    }
    return 0;
}
