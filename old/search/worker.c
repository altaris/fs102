#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const int PRIMES[] = {3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,  67,
                             71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
                             163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251};
#define NUM_PRIMES ((int)(sizeof(PRIMES) / sizeof(PRIMES[0])))
#define MAX_PRIME 251

/**
 * Square roots of -r modulo PRIMES[i], precomputed by init_roots():
 * ROOTS[i][r][0 .. NUM_ROOTS[i][r] - 1] are the b in [0, p) with
 * b^2 + r = 0 mod p, in increasing order. An odd prime has at most 2.
 */
static uint8_t ROOTS[NUM_PRIMES][MAX_PRIME][2];
static uint8_t NUM_ROOTS[NUM_PRIMES][MAX_PRIME];

/**
 * For d > 4p^2, stage 1's witness search at p reduces to "is -d a nonzero
 * square mod p": with b a root, parity-matched to d and moved into (-p, p],
 * the form (p, b, (b^2 + d) / 4p) is already reduced (c > p since d > 4p^2)
 * and primitive (p prime, 0 < |b| < p), so it is a witness iff b != 0. Above
 * FAST_D_MIN this holds for all PRIMES.
 */
#define FAST_D_MIN ((uint64_t)4 * MAX_PRIME * MAX_PRIME + 1)

/**
 * Wheel over the first WHEEL_PRIMES primes, precomputed by init_wheel():
 * WHEEL_OFFSETS[0 .. NUM_WHEEL_OFFSETS - 1] are the k in [0, WHEEL_SIZE) with
 * k = 0, 3 mod 4 and -k a zero or non-square mod each wheel prime. Any other
 * d >= FAST_D_MIN has a witness at a wheel prime, so it can be skipped.
 */
#define WHEEL_PRIMES 8 // 3 .. 23: WHEEL_SIZE = 446185740 (fits in uint32_t), 0.49% of d kept
static uint64_t WHEEL_SIZE;
static uint32_t *WHEEL_OFFSETS;
static int NUM_WHEEL_OFFSETS;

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
 * @brief Fill ROOTS and NUM_ROOTS. Must be called once before stage_1().
 */
static void init_roots(void)
{
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        int p = PRIMES[i];
        for (int b = 0; b < p; ++b)
        {
            int r = (p - (b * b) % p) % p; // b^2 + r = 0 mod p
            ROOTS[i][r][NUM_ROOTS[i][r]++] = (uint8_t)b;
        }
    }
}

/**
 * @brief Check whether -r is a nonzero square mod PRIMES[i].
 *
 * @param r Must be in [0, PRIMES[i]).
 */
static inline bool is_nonzero_square(int i, int r)
{
    return r != 0 && NUM_ROOTS[i][r] > 0;
}

/**
 * @brief Check whether -d is a nonzero square mod one of PRIMES[i_from .. i_to - 1].
 *
 * For d >= FAST_D_MIN, this is exactly whether stage 1 finds a witness at
 * one of these primes.
 */
static inline bool has_nonzero_root(uint64_t d, int i_from, int i_to)
{
    // Fully unrolled, each PRIMES[i] becomes a compile-time constant, so the
    // compiler replaces d % PRIMES[i] with a much cheaper multiplication
#pragma GCC unroll 64
    for (int i = i_from; i < i_to; ++i)
        if (is_nonzero_square(i, (int)(d % PRIMES[i])))
            return true;
    return false;
}

/**
 * @brief Fill WHEEL_SIZE, WHEEL_OFFSETS and NUM_WHEEL_OFFSETS.
 *
 * Builds the wheel one prime at a time: starting from the offsets {0, 3} mod
 * 4, each prime p extends the offsets o mod M to o + k * M mod M * p for k in
 * [0, p), keeping those p does not rule out. The result comes out sorted.
 *
 * Must be called once, after init_roots() and before scan_wheel().
 */
static void init_wheel(void)
{
    WHEEL_SIZE = 4;
    NUM_WHEEL_OFFSETS = 2;
    WHEEL_OFFSETS = malloc(NUM_WHEEL_OFFSETS * sizeof(*WHEEL_OFFSETS));
    if (WHEEL_OFFSETS == NULL)
    {
        fprintf(stderr, "Out of memory\n");
        exit(1);
    }
    WHEEL_OFFSETS[0] = 0;
    WHEEL_OFFSETS[1] = 3;

    for (int i = 0; i < WHEEL_PRIMES; ++i)
    {
        int p = PRIMES[i];
        uint32_t *next = malloc((size_t)NUM_WHEEL_OFFSETS * p * sizeof(*next));
        if (next == NULL)
        {
            fprintf(stderr, "Out of memory\n");
            exit(1);
        }
        int num_next = 0;
        for (int k = 0; k < p; ++k)
        {
            for (int j = 0; j < NUM_WHEEL_OFFSETS; ++j)
            {
                uint32_t o = WHEEL_OFFSETS[j] + (uint32_t)(k * WHEEL_SIZE);
                if (!is_nonzero_square(i, (int)(o % p)))
                    next[num_next++] = o;
            }
        }
        free(WHEEL_OFFSETS);
        WHEEL_OFFSETS = next;
        NUM_WHEEL_OFFSETS = num_next;
        WHEEL_SIZE *= p;
    }
}

/**
 * @brief Pure Gauß reduction operator.
 *
 * Reduces the binary quadratic form f = (a, b, c) in place to its unique
 * reduced representative satisfying -a < b <= a <= c, with b >= 0 if a == c.
 *
 * @param f Positive definite form to reduce.
 */
static inline void reduce(Form *f)
{
    while (1)
    {
        // q = ceil((b - a) / 2a), so that b - 2aq lies in (-a, a]
        int64_t q = (f->b > f->a) ? (f->b + f->a - 1) / (2 * f->a) : (f->b - f->a) / (2 * f->a);
        // (a, b, c) -> (a, b - 2aq, aq^2 - bq + c), using the old b for c
        f->c += f->a * q * q - f->b * q;
        f->b -= 2 * f->a * q;
        if (f->a > f->c)
        {
            int64_t tmp = f->a;
            f->a = f->c;
            f->c = tmp;
            f->b = -f->b;
        }
        else if (f->a == f->c && f->b < 0)
        {
            f->b = -f->b;
        }
        else
        {
            break; // Reduced: -a < b <= a <= c
        }
    }
}

/**
 * @brief Pure asymmetry property check.
 *
 * @return true iff 0 < |b| < a < c.
 */
static inline bool is_asymmetric(Form f)
{
    int64_t abs_b = (f.b < 0) ? -f.b : f.b;
    return (abs_b > 0 && abs_b < f.a && f.a < f.c);
}

/**
 * @brief Stage 1: fast small-prime witness filter, for d < FAST_D_MIN.
 *
 * Larger d use has_nonzero_root() instead, see FAST_D_MIN.
 *
 * @param d Discriminant magnitude (form discriminant is delta = -d).
 * @return true if a witness was found, i.e. d is not FS.
 */
static inline bool stage_1(uint64_t d)
{
    Form tmp; // scratchpad form
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        int64_t p = PRIMES[i];
        if (d <= (uint64_t)(4 * p))
            continue;
        // Candidates b with b^2 + d = 0 mod p, looked up instead of searched
        int r = (int)(d % p);
        for (int k = 0; k < NUM_ROOTS[i][r]; ++k)
        {
            tmp.a = p;
            tmp.b = ROOTS[i][r][k];
            if (((tmp.b ^ d) & 1) != 0) // b and d don't have same parity
                tmp.b += p;
            tmp.c = (tmp.b * tmp.b + (int64_t)d) / (4 * p);
            reduce(&tmp);
            uint64_t abs_b = (tmp.b < 0) ? -tmp.b : tmp.b;
            if (is_asymmetric(tmp) && gcd_3(tmp.a, abs_b, tmp.c) == 1)
                return true;
        }
    }
    return false;
}

/**
 * @brief Stage 2: exhaustive search.
 *
 * Exhaustively searches reduced forms with a <= sqrt(d/3) for a primitive
 * asymmetric one.
 *
 * @param d Discriminant magnitude (form discriminant is -d).
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
static inline bool stage_2(uint64_t d)
{
    uint64_t max_a = (uint64_t)sqrt((double)d / 3.0);
    for (uint64_t a = 2; a <= max_a; ++a)
    {
        for (uint64_t b = 1; b < a; ++b)
        {
            uint64_t num = b * b + d;
            if (num % (4 * a) == 0)
            {
                uint64_t c = num / (4 * a);
                if (c > a && gcd_3(a, b, c) == 1)
                    return true;
            }
        }
    }
    return false;
}

/**
 * @brief Print an FS discriminant.
 *
 * FS discriminants are rare: flush so the caller sees them right away instead
 * of when the (pipe) buffer fills up.
 */
static void print_fs(uint64_t d)
{
    printf("%" PRIu64 "\n", d);
    fflush(stdout);
}

/**
 * @brief Print the FS discriminants in [d_start, d_end], for d < FAST_D_MIN.
 *
 * Runs stage 1 and 2 on every valid d.
 *
 * @param d_start Must be 0 or 3 mod 4.
 */
static void scan_small(uint64_t d_start, uint64_t d_end)
{
    // Valid magnitudes alternate between 3 mod 4 and 0 mod 4: step +1, then +3
    for (uint64_t d = d_start; d <= d_end; d += (d % 4 == 3) ? 1 : 3)
        if (!stage_1(d) && !stage_2(d))
            print_fs(d);
}

/**
 * @brief Print the FS discriminants in [d_start, d_end], for d >= FAST_D_MIN.
 *
 * Only visits the d that the wheel primes cannot rule out, and checks them
 * against the remaining primes before running stage 2.
 */
static void scan_wheel(uint64_t d_start, uint64_t d_end)
{
    for (uint64_t base = d_start - d_start % WHEEL_SIZE; base <= d_end; base += WHEEL_SIZE)
    {
        for (int k = 0; k < NUM_WHEEL_OFFSETS; ++k)
        {
            uint64_t d = base + WHEEL_OFFSETS[k];
            if (d < d_start)
                continue;
            if (d > d_end)
                return;
            if (!has_nonzero_root(d, WHEEL_PRIMES, NUM_PRIMES) && !stage_2(d))
                print_fs(d);
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        fprintf(stderr, "Usage: %s <d_start> <d_end>\n", argv[0]);
        return 1;
    }

    uint64_t d_start = strtoull(argv[1], NULL, 10);
    uint64_t d_end = strtoull(argv[2], NULL, 10);
    // "round up" d_start to next valid discriminant magnitude
    // i.e. number = 0, 3 mod 4
    if (d_start % 4 == 1)
        d_start += 2;
    else if (d_start % 4 == 2)
        d_start += 1;

    init_roots();
    init_wheel();
    if (d_start < FAST_D_MIN)
        scan_small(d_start, (d_end < FAST_D_MIN) ? d_end : FAST_D_MIN - 1);
    if (d_end >= FAST_D_MIN)
        scan_wheel((d_start > FAST_D_MIN) ? d_start : FAST_D_MIN, d_end);

    return 0;
}
