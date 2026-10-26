#include "dataset.h"

/**
 * @brief Read n_bytes bytes into x, little-endian.
 */
static bool read_uint(FILE *f, uint64_t *x, int n_bytes)
{
    *x = 0;
    for (int i = 0; i < n_bytes; ++i)
    {
        int c = fgetc(f);
        if (c == EOF)
            return false;
        *x |= (uint64_t)c << (8 * i);
    }
    return true;
}

/**
 * @brief Write the n_bytes least significant bytes of x, little-endian.
 */
static void write_uint(FILE *f, uint64_t x, int n_bytes)
{
    for (int i = 0; i < n_bytes; ++i)
        fputc((int)((x >> (8 * i)) & 0xFF), f);
}

bool dataset_read_header(FILE *f, uint64_t *wheel_modulus, uint64_t *n_periods, int *n_sieve_primes)
{
    uint64_t n;
    if (!read_uint(f, wheel_modulus, 8) || !read_uint(f, n_periods, 8) || !read_uint(f, &n, 1))
        return false;
    *n_sieve_primes = (int)n;
    return true;
}

void dataset_write_header(FILE *f, uint64_t wheel_modulus, uint64_t n_periods, int n_sieve_primes)
{
    write_uint(f, wheel_modulus, 8);
    write_uint(f, n_periods, 8);
    write_uint(f, (uint64_t)n_sieve_primes, 1);
}

bool dataset_read_record(FILE *f, uint128_t *d, uint64_t *a, uint64_t *b)
{
    uint64_t low, high;
    if (!read_uint(f, &low, 8) || !read_uint(f, &high, 8) || !read_uint(f, a, 8) || !read_uint(f, b, 8))
        return false;
    *d = (uint128_t)high << 64 | low;
    return true;
}

void dataset_write_record(FILE *f, uint128_t d, uint64_t a, uint64_t b)
{
    write_uint(f, (uint64_t)d, 8);         // least significant half, little-endian
    write_uint(f, (uint64_t)(d >> 64), 8); // most significant half
    write_uint(f, a, 8);
    write_uint(f, b, 8);
}
