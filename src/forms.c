#include "forms.h"

#include <math.h>

#include "tables.h"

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

int forms_num_primes(void)
{
    return NUM_PRIMES;
}

/**
 * The type P witness at p is (p, |b|, c) with b^2 = -d mod p, b in (-p, p)
 * with the parity of d, and c = (b^2 + d) / 4p, provided that 0 < |b| < p < c.
 * It is then reduced, and primitive since p is prime and does not divide b.
 * Both roots of -d mod p give the same |b|.
 *
 * For d >= FAST_D_MIN, c > p always holds, so d is type P iff -d is a nonzero
 * square mod some prime of PRIMES.
 */
bool has_type_p_witness(uint64_t d, Form *w)
{
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        uint64_t p = PRIMES[i];
        int r = (int)(d % p);
        if (r == 0 || NUM_ROOTS[i][r] == 0) // b would be 0 mod p, or no root
            continue;
        uint64_t abs_b = ROOTS[i][r][0];
        if (((abs_b ^ d) & 1) != 0) // b and d don't have same parity: b -= p
            abs_b = p - abs_b;
        uint64_t c = (abs_b * abs_b + d) / (4 * p); // fits: abs_b < p, d <= 1e19
        if (c > p)
        {
            w->a = (int64_t)p;
            w->b = (int64_t)abs_b;
            w->c = (int64_t)c;
            return true;
        }
    }
    return false;
}

/**
 * Exhaustively searches reduced forms with 3a^2 < d for a primitive
 * asymmetric one.
 */
bool has_type_e_witness(uint64_t d, Form *w)
{
    // Largest a with 3a^2 < d: the floating point estimate can be off by one
    // for large d, so it is corrected with exact integer arithmetic
    uint64_t max_a = (uint64_t)sqrt((double)d / 3.0);
    while (max_a > 0 && 3 * max_a * max_a >= d)
        --max_a;
    while (3 * (max_a + 1) * (max_a + 1) < d)
        ++max_a;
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
                    w->a = (int64_t)a;
                    w->b = (int64_t)b;
                    w->c = (int64_t)c;
                    return true;
                }
            }
        }
    }
    return false;
}

bool is_witness(uint64_t d, Form f)
{
    if (!(0 < f.b && f.b < f.a && f.a < f.c))
        return false;
    uint64_t a = (uint64_t)f.a, b = (uint64_t)f.b, c = (uint64_t)f.c;
    // A witness has 3a^2 < d, check it first so that b^2 + d < 4d / 3 fits
    if (a > UINT32_MAX || a * a > (d - 1) / 3)
        return false;
    uint64_t num = b * b + d;
    return num % (4 * a) == 0 && num / (4 * a) == c && gcd_3(a, b, c) == 1;
}
