#include "dataset.h"

/**
 * @brief Write the num_bytes low bytes of x, little-endian.
 */
static void write_uint(FILE *f, uint64_t x, int num_bytes)
{
    for (int i = 0; i < num_bytes; ++i)
        fputc((int)((x >> (8 * i)) & 0xFF), f);
}

void dataset_write_header(FILE *f, uint64_t wheel_size, uint64_t block, int num_primes)
{
    write_uint(f, wheel_size, 8);
    write_uint(f, block, 8);
    write_uint(f, (uint64_t)num_primes, 1);
}

void dataset_write_record(FILE *f, uint128_t d, uint64_t a, uint64_t b)
{
    write_uint(f, (uint64_t)d, 8); // low half first: little-endian
    write_uint(f, (uint64_t)(d >> 64), 8);
    write_uint(f, a, 8);
    write_uint(f, b, 8);
}

void dataset_write_trailer(FILE *f)
{
    dataset_write_record(f, ~(uint128_t)0, UINT64_MAX, UINT64_MAX);
}

/**
 * @brief Read num_bytes bytes into x, little-endian.
 *
 * @return true, or false if the file ends before.
 */
static bool read_uint(FILE *f, uint64_t *x, int num_bytes)
{
    *x = 0;
    for (int i = 0; i < num_bytes; ++i)
    {
        int c = fgetc(f);
        if (c == EOF)
            return false;
        *x |= (uint64_t)c << (8 * i);
    }
    return true;
}

bool dataset_read_header(FILE *f, uint64_t *wheel_size, uint64_t *block, int *num_primes)
{
    uint64_t n;
    if (!read_uint(f, wheel_size, 8) || !read_uint(f, block, 8) || !read_uint(f, &n, 1))
        return false;
    *num_primes = (int)n;
    return true;
}

bool dataset_read_record(FILE *f, uint128_t *d, uint64_t *a, uint64_t *b)
{
    uint64_t low, high;
    if (!read_uint(f, &low, 8) || !read_uint(f, &high, 8) || !read_uint(f, a, 8) || !read_uint(f, b, 8))
        return false;
    *d = (uint128_t)high << 64 | low;
    return true;
}
