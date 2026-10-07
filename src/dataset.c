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

void dataset_write_record(FILE *f, uint64_t d, uint32_t a, uint32_t b)
{
    write_uint(f, d, 8);
    write_uint(f, a, 4);
    write_uint(f, b, 4);
}

void dataset_write_trailer(FILE *f)
{
    dataset_write_record(f, UINT64_MAX, UINT32_MAX, UINT32_MAX);
}
