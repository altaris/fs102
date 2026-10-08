#include "sieve_gpu.h"

#include <stdio.h>
#include <stdlib.h>

#include "tables.h"

#if NUM_WHEELS != 4
#error "sieve_kernel() expects 4 wheels"
#endif

// GPU threads per row, see sieve_kernel()
#define THREADS 256

// The sieve primes are applied in groups, see sieve_kernel()
#define SIEVE_GROUP 4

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

// The sieve primes p, and WHEEL_SIZE mod p
__constant__ int SIEVE_PRIMES[NUM_SIEVE_PRIMES];
__constant__ int WHEEL_SIZE_MOD[NUM_SIEVE_PRIMES];

/**
 * @brief Sieve the wheel residues of a block.
 *
 * A row is the residues r = s + t3 mod WHEEL_SIZE with the same sum
 * s = WHEEL_TERMS_0[i0] + WHEEL_TERMS_1[i1] + WHEEL_TERMS_2[i2] mod WHEEL_SIZE,
 * and t3 = WHEEL_TERMS_3[i3] for each i3. Each GPU thread block takes one row,
 * and its threads share the i3.
 *
 * For each of its residues r, a thread starts from a word of 64 bits, bit k
 * for the candidate base + r + k WHEEL_SIZE of the block, and ANDs it with
 * the mask of r mod p, for each sieve prime p: this clears the bits of the
 * candidates with a type P witness at p, see SIEVE_MASKS in tables.h and
 * SIEVE_MASKS_SHIFTED in worker.c. If any bit is left, it appends r to
 * survivors. Each prime clears about half of the bits, so the word is usually
 * 0 after a few primes: the thread stops then, checking once every
 * SIEVE_GROUP primes.
 *
 * r mod p is computed in 32 bits from s mod p (once per row) and t3 mod p (a
 * table): r = s + t3, minus WHEEL_SIZE if s + t3 >= WHEEL_SIZE, so
 * r mod p = s mod p + t3 mod p, minus WHEEL_SIZE mod p in that case, mod p.
 *
 * @param terms_mod WHEEL_TERMS_3[i3] mod p, at [i * NUM_WHEEL_TERMS_3 + i3]
 *        for the i-th sieve prime p.
 */
__global__ void sieve_kernel(const uint64_t *terms_0, const uint64_t *terms_1, const uint64_t *terms_2,
                             const uint64_t *terms_3, const uint8_t *terms_mod, const uint64_t *masks, uint64_t r_low,
                             Survivor *survivors, unsigned long long *count)
{
    // The row (i0, i1, i2), from the index of the thread block
    const uint64_t row = blockIdx.x;
    const int i2 = (int)(row % NUM_WHEEL_TERMS_2);
    const int i1 = (int)(row / NUM_WHEEL_TERMS_2 % NUM_WHEEL_TERMS_1);
    const int i0 = (int)(row / NUM_WHEEL_TERMS_2 / NUM_WHEEL_TERMS_1);
    uint64_t s = terms_0[i0] + terms_1[i1];
    if (s >= WHEEL_SIZE)
        s -= WHEEL_SIZE;
    s += terms_2[i2];
    if (s >= WHEEL_SIZE)
        s -= WHEEL_SIZE;

    // s mod p for each sieve prime p, shared by the threads of the row
    __shared__ int s_mod[NUM_SIEVE_PRIMES];
    for (int i = threadIdx.x; i < NUM_SIEVE_PRIMES; i += blockDim.x)
        s_mod[i] = (int)(s % SIEVE_PRIMES[i]);
    __syncthreads();

    for (int i3 = threadIdx.x; i3 < NUM_WHEEL_TERMS_3; i3 += blockDim.x)
    {
        uint64_t r = s + terms_3[i3];
        const bool wrapped = r >= WHEEL_SIZE;
        if (wrapped)
            r -= WHEEL_SIZE;

        uint64_t bits = (r < r_low) ? ~1ULL : ~0ULL;
        for (int j = 0; j < NUM_SIEVE_PRIMES; j += SIEVE_GROUP)
        {
#pragma unroll
            for (int i = j; i < j + SIEVE_GROUP && i < NUM_SIEVE_PRIMES; ++i)
            {
                // r mod p, from -p < m < 2p
                int m = s_mod[i] + terms_mod[i * NUM_WHEEL_TERMS_3 + i3] - (wrapped ? WHEEL_SIZE_MOD[i] : 0);
                if (m < 0)
                    m += SIEVE_PRIMES[i];
                else if (m >= SIEVE_PRIMES[i])
                    m -= SIEVE_PRIMES[i];
                bits &= masks[i * MAX_PRIME + m];
            }
            if (!bits)
                break;
        }

        if (bits)
        {
            const unsigned long long k = atomicAdd(count, 1ULL);
            if (k < MAX_SURVIVORS)
                survivors[k] = {row * NUM_WHEEL_TERMS_3 + i3, r, bits};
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

extern "C" Survivor *gpu_sieve_block(const uint64_t *masks, uint64_t r_low, size_t *count)
{
    // The constants of the sieve primes
    int primes[NUM_SIEVE_PRIMES], wheel_size_mod[NUM_SIEVE_PRIMES];
    static uint8_t terms_mod[NUM_SIEVE_PRIMES][NUM_WHEEL_TERMS_3];
    for (int i = 0; i < NUM_SIEVE_PRIMES; ++i)
    {
        primes[i] = PRIMES[WHEEL_PRIMES + i];
        wheel_size_mod[i] = (int)(WHEEL_SIZE % primes[i]);
        for (int i3 = 0; i3 < NUM_WHEEL_TERMS_3; ++i3)
            terms_mod[i][i3] = (uint8_t)(WHEEL_TERMS_3[i3] % primes[i]);
    }
    CHECK(cudaMemcpyToSymbol(SIEVE_PRIMES, primes, sizeof primes));
    CHECK(cudaMemcpyToSymbol(WHEEL_SIZE_MOD, wheel_size_mod, sizeof wheel_size_mod));

    // The tables, and room for the survivors and their count
    uint64_t *gpu_terms_0 = to_gpu(WHEEL_TERMS_0, NUM_WHEEL_TERMS_0);
    uint64_t *gpu_terms_1 = to_gpu(WHEEL_TERMS_1, NUM_WHEEL_TERMS_1);
    uint64_t *gpu_terms_2 = to_gpu(WHEEL_TERMS_2, NUM_WHEEL_TERMS_2);
    uint64_t *gpu_terms_3 = to_gpu(WHEEL_TERMS_3, NUM_WHEEL_TERMS_3);
    uint8_t *gpu_terms_mod = to_gpu(&terms_mod[0][0], NUM_SIEVE_PRIMES * NUM_WHEEL_TERMS_3);
    uint64_t *gpu_masks = to_gpu(masks, NUM_SIEVE_PRIMES * MAX_PRIME);
    Survivor *gpu_survivors;
    CHECK(cudaMalloc(&gpu_survivors, MAX_SURVIVORS * sizeof(Survivor)));
    unsigned long long *gpu_count;
    CHECK(cudaMalloc(&gpu_count, sizeof(unsigned long long)));
    CHECK(cudaMemset(gpu_count, 0, sizeof(unsigned long long)));

    // One GPU thread block per row
    const unsigned int rows = NUM_WHEEL_TERMS_0 * NUM_WHEEL_TERMS_1 * NUM_WHEEL_TERMS_2;
    sieve_kernel<<<rows, THREADS>>>(gpu_terms_0, gpu_terms_1, gpu_terms_2, gpu_terms_3, gpu_terms_mod, gpu_masks, r_low,
                                    gpu_survivors, gpu_count);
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
        perror("gpu_sieve_block");
        exit(1);
    }
    CHECK(cudaMemcpy(survivors, gpu_survivors, n * sizeof(Survivor), cudaMemcpyDeviceToHost));
    qsort(survivors, n, sizeof(Survivor), compare_order);

    cudaFree(gpu_terms_0);
    cudaFree(gpu_terms_1);
    cudaFree(gpu_terms_2);
    cudaFree(gpu_terms_3);
    cudaFree(gpu_terms_mod);
    cudaFree(gpu_masks);
    cudaFree(gpu_survivors);
    cudaFree(gpu_count);
    *count = n;
    return survivors;
}
