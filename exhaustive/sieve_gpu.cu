#include "sieve_gpu.h"

#include <stdio.h>
#include <stdlib.h>

#include "tables.h"

#if N_SUB_WHEELS != 4
#error "sieve_kernel() expects 4 sub-wheels"
#endif

// GPU threads per row, see sieve_kernel()
#define THREADS 256

// The sieve primes are applied in groups, see sieve_kernel()
#define SIEVE_GROUP 4

// The masks are loaded 128 bits, i.e. one ulonglong2, at a time
#define N_MASK_PAIRS (N_MASK_WORDS / 2)

// Room for the survivors of a block: they are rare, except for the small d of
// block 0 (about 10^5)
#define MAX_SURVIVORS (1 << 22)

/**
 * @brief Exit with a message if a CUDA call failed.
 */
#define CHECK(call)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t err = (call);                                                                                      \
        if (err != cudaSuccess)                                                                                        \
        {                                                                                                              \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));                               \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

// The sieve primes p, and WHEEL_MODULUS mod p
__constant__ int SIEVE_PRIMES[N_SIEVE_PRIMES];
__constant__ int WHEEL_MODULUS_MOD[N_SIEVE_PRIMES];

/**
 * @brief Whether any of the bits of a residue are set.
 */
__device__ __forceinline__ bool any(const uint64_t bits[N_MASK_WORDS])
{
    uint64_t x = 0;
#pragma unroll
    for (int w = 0; w < N_MASK_WORDS; ++w)
        x |= bits[w];
    return x != 0;
}

/**
 * @brief Sieve the wheel residues of a block.
 *
 * A row is the residues r = s + t3 mod WHEEL_MODULUS with the same sum
 * s = L0[i0] + L1[i1] + L2[i2] mod WHEEL_MODULUS, and t3 = L3[i3] for each i3,
 * where Li is LIFTED_SUSPICIOUS_RESIDUES_i. Each GPU thread block takes one
 * row, and its threads share the i3.
 *
 * For each of its residues r, a thread starts from BLOCK_N_PERIODS bits (in
 * 64-bit words, loaded two at a time), bit k for the candidate
 * base + r + k WHEEL_MODULUS of the block, and ANDs them with
 * the mask of r mod p, for each sieve prime p: this clears the bits of the
 * candidates with a type A_p witness, see SIEVE_MASKS in tables.h and
 * SIEVE_MASKS_SHIFTED in worker.c. If any bit is left, it appends r to
 * survivors. Each prime clears about half of the bits, so the bits are usually
 * 0 after a few primes: the thread stops then, checking once every
 * SIEVE_GROUP primes.
 *
 * r mod p is computed in 32 bits from s mod p (once per row) and t3 mod p (a
 * table): r = s + t3, minus WHEEL_MODULUS if s + t3 >= WHEEL_MODULUS, so
 * r mod p = s mod p + t3 mod p, minus WHEEL_MODULUS mod p in that case, mod p.
 *
 * @param lifts_3_mod LIFTED_SUSPICIOUS_RESIDUES_3[i3] mod p, at
 *        [i * WHEEL_SIZE_3 + i3] for the i-th sieve prime p.
 */
__global__ void sieve_kernel(const uint64_t *lifts_0, const uint64_t *lifts_1, const uint64_t *lifts_2,
                             const uint64_t *lifts_3, const uint8_t *lifts_3_mod, const ulonglong2 *masks, uint64_t r_low,
                             Survivor *survivors, unsigned long long *count)
{
    // The row (i0, i1, i2), from the index of the thread block
    const uint64_t row = blockIdx.x;
    const int i2 = (int)(row % WHEEL_SIZE_2);
    const int i1 = (int)(row / WHEEL_SIZE_2 % WHEEL_SIZE_1);
    const int i0 = (int)(row / WHEEL_SIZE_2 / WHEEL_SIZE_1);
    uint64_t s = lifts_0[i0] + lifts_1[i1];
    if (s >= WHEEL_MODULUS)
        s -= WHEEL_MODULUS;
    s += lifts_2[i2];
    if (s >= WHEEL_MODULUS)
        s -= WHEEL_MODULUS;

    // s mod p for each sieve prime p, shared by the threads of the row
    __shared__ int s_mod[N_SIEVE_PRIMES];
    for (int i = threadIdx.x; i < N_SIEVE_PRIMES; i += blockDim.x)
        s_mod[i] = (int)(s % SIEVE_PRIMES[i]);
    __syncthreads();

    for (int i3 = threadIdx.x; i3 < WHEEL_SIZE_3; i3 += blockDim.x)
    {
        uint64_t r = s + lifts_3[i3];
        const bool wrapped = r >= WHEEL_MODULUS;
        if (wrapped)
            r -= WHEEL_MODULUS;

        uint64_t bits[N_MASK_WORDS];
#pragma unroll
        for (int w = 0; w < N_MASK_WORDS; ++w)
            bits[w] = ~0ULL;
        if (r < r_low)
            bits[0] = ~1ULL;
        for (int j = 0; j < N_SIEVE_PRIMES; j += SIEVE_GROUP)
        {
#pragma unroll
            for (int i = j; i < j + SIEVE_GROUP && i < N_SIEVE_PRIMES; ++i)
            {
                // r mod p, from -p < m < 2p
                int m = s_mod[i] + lifts_3_mod[i * WHEEL_SIZE_3 + i3] - (wrapped ? WHEEL_MODULUS_MOD[i] : 0);
                if (m < 0)
                    m += SIEVE_PRIMES[i];
                else if (m >= SIEVE_PRIMES[i])
                    m -= SIEVE_PRIMES[i];
                const ulonglong2 *mask = &masks[(i * MAX_PRIME + m) * N_MASK_PAIRS];
#pragma unroll
                for (int w = 0; w < N_MASK_PAIRS; ++w)
                {
                    const ulonglong2 pair = mask[w];
                    bits[2 * w] &= pair.x;
                    bits[2 * w + 1] &= pair.y;
                }
            }
            if (!any(bits))
                break;
        }

        if (any(bits))
        {
            const unsigned long long k = atomicAdd(count, 1ULL);
            if (k < MAX_SURVIVORS)
            {
                survivors[k].order = row * WHEEL_SIZE_3 + i3;
                survivors[k].r = r;
#pragma unroll
                for (int w = 0; w < N_MASK_WORDS; ++w)
                    survivors[k].bits[w] = bits[w];
            }
        }
    }
}

/**
 * @brief Copy n values from the CPU to a new array on the GPU.
 */
template <typename T> static T *to_gpu(const T *values, size_t n)
{
    T *gpu_values;
    CHECK(cudaMalloc(&gpu_values, n * sizeof(T)));
    CHECK(cudaMemcpy(gpu_values, values, n * sizeof(T), cudaMemcpyHostToDevice));
    return gpu_values;
}

static int compare_order(const void *a, const void *b)
{
    const uint64_t x = ((const Survivor *)a)->order, y = ((const Survivor *)b)->order;
    return (x > y) - (x < y);
}

extern "C" Survivor *sieve_block(const uint64_t *masks, uint64_t r_low, size_t *n_survivors)
{
    // The constants of the sieve primes
    int primes[N_SIEVE_PRIMES], wheel_modulus_mod[N_SIEVE_PRIMES];
    static uint8_t lifts_3_mod[N_SIEVE_PRIMES][WHEEL_SIZE_3];
    for (int i = 0; i < N_SIEVE_PRIMES; ++i)
    {
        primes[i] = PRIMES[N_WHEEL_PRIMES + i];
        wheel_modulus_mod[i] = (int)(WHEEL_MODULUS % primes[i]);
        for (int i3 = 0; i3 < WHEEL_SIZE_3; ++i3)
            lifts_3_mod[i][i3] = (uint8_t)(LIFTED_SUSPICIOUS_RESIDUES_3[i3] % primes[i]);
    }
    CHECK(cudaMemcpyToSymbol(SIEVE_PRIMES, primes, sizeof primes));
    CHECK(cudaMemcpyToSymbol(WHEEL_MODULUS_MOD, wheel_modulus_mod, sizeof wheel_modulus_mod));

    // The tables, and room for the survivors and their count
    uint64_t *gpu_lifts_0 = to_gpu(LIFTED_SUSPICIOUS_RESIDUES_0, WHEEL_SIZE_0);
    uint64_t *gpu_lifts_1 = to_gpu(LIFTED_SUSPICIOUS_RESIDUES_1, WHEEL_SIZE_1);
    uint64_t *gpu_lifts_2 = to_gpu(LIFTED_SUSPICIOUS_RESIDUES_2, WHEEL_SIZE_2);
    uint64_t *gpu_lifts_3 = to_gpu(LIFTED_SUSPICIOUS_RESIDUES_3, WHEEL_SIZE_3);
    uint8_t *gpu_lifts_3_mod = to_gpu(&lifts_3_mod[0][0], N_SIEVE_PRIMES * WHEEL_SIZE_3);
    // N_MASK_PAIRS ulonglong2 per mask, so that a thread loads 2 words at once
    ulonglong2 *gpu_masks = to_gpu((const ulonglong2 *)masks, N_SIEVE_PRIMES * MAX_PRIME * N_MASK_PAIRS);
    Survivor *gpu_survivors;
    CHECK(cudaMalloc(&gpu_survivors, MAX_SURVIVORS * sizeof(Survivor)));
    unsigned long long *gpu_count;
    CHECK(cudaMalloc(&gpu_count, sizeof(unsigned long long)));
    CHECK(cudaMemset(gpu_count, 0, sizeof(unsigned long long)));

    // One GPU thread block per row
    const unsigned int rows = WHEEL_SIZE_0 * WHEEL_SIZE_1 * WHEEL_SIZE_2;
    sieve_kernel<<<rows, THREADS>>>(gpu_lifts_0, gpu_lifts_1, gpu_lifts_2, gpu_lifts_3, gpu_lifts_3_mod, gpu_masks,
                                    r_low, gpu_survivors, gpu_count);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    unsigned long long n;
    CHECK(cudaMemcpy(&n, gpu_count, sizeof n, cudaMemcpyDeviceToHost));
    if (n > MAX_SURVIVORS)
    {
        fprintf(stderr, "%llu survivors, more than MAX_SURVIVORS\n", n);
        exit(1);
    }
    Survivor *survivors = (Survivor *)malloc(n * sizeof(Survivor) + 1);
    if (survivors == NULL)
    {
        perror("sieve_block");
        exit(1);
    }
    CHECK(cudaMemcpy(survivors, gpu_survivors, n * sizeof(Survivor), cudaMemcpyDeviceToHost));
    qsort(survivors, n, sizeof(Survivor), compare_order);

    cudaFree(gpu_lifts_0);
    cudaFree(gpu_lifts_1);
    cudaFree(gpu_lifts_2);
    cudaFree(gpu_lifts_3);
    cudaFree(gpu_lifts_3_mod);
    cudaFree(gpu_masks);
    cudaFree(gpu_survivors);
    cudaFree(gpu_count);
    *n_survivors = n;
    return survivors;
}
