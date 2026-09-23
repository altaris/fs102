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
 * @brief Stage 1: fast small-prime witness filter.
 *
 * @param d Discriminant magnitude (form discriminant is delta = -d).
 * @param residues residues[i] = d mod PRIMES[i].
 * @param f Output: primitive asymmetric reduced witness form, if found.
 * @return true if a witness was found, i.e. d is not FS.
 */
static inline bool stage_1(uint64_t d, const int *residues, Form *f)
{
    Form tmp; // scratchpad form
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        // Kept apart from tmp.a, which reduce() overwrites
        int64_t p = PRIMES[i];
        if (d <= (uint64_t)(4 * p))
            continue;
        // Candidates b with b^2 + d = 0 mod p, looked up instead of searched
        int r = residues[i];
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
            {
                *f = tmp;
                return true;
            }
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
 * @param f Output: primitive asymmetric reduced witness form, if found.
 * @return true if a witness was found, i.e. d is not FS; false if d is
 *         proven FS.
 */
static inline bool stage_2(uint64_t d, Form *f)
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
                {
                    f->a = a;
                    f->b = b;
                    f->c = c;
                    return true;
                }
            }
        }
    }
    return false;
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

    // Compile with -DNO_STAGE_1 to bypass stage 1 entirely and prove or
    // disprove every d with stage 2 alone
#ifndef NO_STAGE_1
    init_roots();
    // residues[i] = d mod PRIMES[i], updated incrementally as d advances
    int residues[NUM_PRIMES];
    for (int i = 0; i < NUM_PRIMES; ++i)
        residues[i] = (int)(d_start % PRIMES[i]);
#endif

    // Valid magnitudes alternate between 3 mod 4 and 0 mod 4: step +1, then +3
    for (uint64_t d = d_start; d <= d_end;)
    {
        Form witness;
#ifdef NO_STAGE_1
        bool has_witness = stage_2(d, &witness);
#else
        bool has_witness = stage_1(d, residues, &witness) || stage_2(d, &witness);
#endif
        if (has_witness)
        {
            // Compile with -DPRINT_WITNESS to also print the witness form of
            // non-FS discriminants
#ifdef PRINT_WITNESS
            printf("%" PRIu64, d);
            printf(" %" PRId64 " %" PRId64 " %" PRId64 "\n", witness.a, witness.b, witness.c);
#endif
        }
        else
        {
            printf("%" PRIu64 "\n", d);
            // FS discriminants are rare: flush so the caller sees them right
            // away instead of when the (pipe) buffer fills up
            fflush(stdout);
        }

        int step = (d % 4 == 3) ? 1 : 3;
        d += step;
#ifndef NO_STAGE_1
        for (int i = 0; i < NUM_PRIMES; ++i)
        {
            residues[i] += step; // step <= 3 <= p: one wrap is enough
            if (residues[i] >= PRIMES[i])
                residues[i] -= PRIMES[i];
        }
#endif
    }

    return 0;
}
