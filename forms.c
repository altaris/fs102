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
 * @brief GCD of three numbers, c possibly beyond 64 bits.
 */
static inline uint64_t gcd_3(uint64_t a, uint64_t b, uint128_t c)
{
    if (a == 1 || b == 1 || c == 1)
        return 1;
    uint64_t g = gcd_2(a, b);
    return gcd_2(g, (uint64_t)(c % g));
}

int forms_num_primes(void)
{
    return NUM_PRIMES;
}

/**
 * The type P witness at 2 is (2, 1, (d + 1) / 8), for d = 7 mod 8 and d > 15
 * (Swift's test (a)): then 8 divides d + 1, c = (d + 1) / 8 > 2 and b = 1, so
 * it is reduced and primitive.
 *
 * The type P witness at an odd p is (p, |b|, c) with b^2 = -d mod p, b in
 * (-p, p) with the parity of d, and c = (b^2 + d) / 4p, provided that
 * 0 < |b| < p < c. It is then reduced, and primitive since p is prime and does
 * not divide b. Both roots of -d mod p give the same |b|.
 *
 * For d >= FAST_D_MIN, c > p always holds, so d is type P iff d = 7 mod 8 or
 * -d is a nonzero square mod some prime of PRIMES.
 */
bool has_type_p_witness(uint128_t d, Form *w)
{
    if (d % 8 == 7 && d > 15)
    {
        w->a = 2;
        w->b = 1;
        w->c = (d + 1) / 8;
        return true;
    }
    for (int i = 0; i < NUM_PRIMES; ++i)
    {
        uint64_t p = PRIMES[i];
        int r = (int)(d % p);
        if (r == 0 || NUM_ROOTS[i][r] == 0) // b would be 0 mod p, or no root
            continue;
        uint64_t abs_b = ROOTS[i][r][0];
        if (((abs_b ^ (uint64_t)d) & 1) != 0) // b and d don't have same parity: b -= p
            abs_b = p - abs_b;
        uint128_t c = (abs_b * abs_b + d) / (4 * p);
        if (c > p)
        {
            w->a = p;
            w->b = abs_b;
            w->c = c;
            return true;
        }
    }
    return false;
}

/**
 * Exhaustively searches reduced forms with 3a^2 < d for a primitive
 * asymmetric one.
 */
bool has_type_e_witness(uint128_t d, Form *w)
{
    // Largest a with 3a^2 < d: the floating point estimate can be off for large
    // d, so it is corrected with exact 128-bit integer arithmetic. a < 2^64
    // since d <= D_MAX_LIMIT.
    uint64_t max_a = (uint64_t)sqrtl((long double)d / 3.0L);
    while (max_a > 0 && 3 * (uint128_t)max_a * max_a >= d)
        --max_a;
    while (3 * (uint128_t)(max_a + 1) * (max_a + 1) < d)
        ++max_a;
    for (uint64_t a = 2; a <= max_a; ++a)
    {
        for (uint64_t b = 1; b < a; ++b)
        {
            uint128_t num = (uint128_t)b * b + d;
            if (num % (4 * (uint128_t)a) == 0)
            {
                uint128_t c = num / (4 * (uint128_t)a);
                if (c > a && gcd_3(a, b, c) == 1)
                {
                    w->a = a;
                    w->b = b;
                    w->c = c;
                    return true;
                }
            }
        }
    }
    return false;
}
