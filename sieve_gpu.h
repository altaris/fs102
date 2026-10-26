#ifndef SIEVE_GPU_H
#define SIEVE_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /**
     * A wheel residue r of the block, with the bits of its candidates
     * base + r + k WHEEL_MODULUS that survive the sieve: bit k of bits[0]
     * for k in [0, 64), bit k - 64 of bits[1] for k in [64, 128).
     * r is the sum of the lifted suspicious residues (i0, i1, i2, i3), see
     * tables.h, and
     * order the index of (i0, i1, i2, i3) in lexicographic order: sorting by
     * order makes the order of the dataset file independent of the GPU.
     */
    typedef struct
    {
        uint64_t order;
        uint64_t r;
        uint64_t bits[2];
    } Survivor;

    /**
     * @brief Sieve all the wheel residues of a block on the GPU.
     *
     * @param masks SIEVE_MASKS_SHIFTED of the block: N_SIEVE_PRIMES rows of
     *        MAX_PRIME masks of 2 words.
     * @param r_low The bit 0 of the residues r < r_low is cleared (block 0
     *        leaves the small d to scan_small()).
     * @param n_survivors Set to the number of survivors.
     * @return The residues with bits left after the sieve, sorted by order,
     *         to be freed by the caller.
     */
    Survivor *sieve_block(const uint64_t *masks, uint64_t r_low, size_t *n_survivors);

#ifdef __cplusplus
}
#endif

#endif
