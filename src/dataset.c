#include "dataset.h"

/**
 * @brief Write the num_bytes low bytes of x, little-endian.
 */
static void write_uint(FILE *f, uint64_t x, int num_bytes)
{
    for (int i = 0; i < num_bytes; ++i)
        fputc((int)((x >> (8 * i)) & 0xFF), f);
}

/**
 * @brief Decode the num_bytes little-endian bytes at buf.
 */
static uint64_t read_uint(const unsigned char *buf, int num_bytes)
{
    uint64_t x = 0;
    for (int i = num_bytes - 1; i >= 0; --i)
        x = (x << 8) | buf[i];
    return x;
}

void dataset_write_header(FILE *f, uint64_t d_min, uint64_t d_max, int num_primes)
{
    write_uint(f, d_min, 8);
    write_uint(f, d_max, 8);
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

const char *dataset_read_header(FILE *f, DatasetHeader *h)
{
    if (fseek(f, 0, SEEK_END) != 0)
        return "cannot seek";
    long size = ftell(f);
    if (size < DATASET_HEADER_SIZE + DATASET_RECORD_SIZE || (size - DATASET_HEADER_SIZE) % DATASET_RECORD_SIZE != 0)
        return "not a dataset: wrong size";

    unsigned char buf[DATASET_HEADER_SIZE];
    if (fseek(f, 0, SEEK_SET) != 0 || fread(buf, 1, DATASET_HEADER_SIZE, f) != DATASET_HEADER_SIZE)
        return "cannot read the header";
    h->d_min = read_uint(buf, 8);
    h->d_max = read_uint(buf + 8, 8);
    h->num_primes = (int)buf[16];
    h->num_records = (uint64_t)(size - DATASET_HEADER_SIZE) / DATASET_RECORD_SIZE - 1;

    unsigned char trailer[DATASET_RECORD_SIZE];
    if (fseek(f, size - DATASET_RECORD_SIZE, SEEK_SET) != 0 ||
        fread(trailer, 1, DATASET_RECORD_SIZE, f) != DATASET_RECORD_SIZE)
        return "cannot read the trailer";
    for (int i = 0; i < DATASET_RECORD_SIZE; ++i)
        if (trailer[i] != 0xFF)
            return "incomplete dataset: no trailer";
    return NULL;
}

int dataset_find_record(FILE *f, const DatasetHeader *h, uint64_t d, uint32_t *a, uint32_t *b)
{
    // Records [lo, hi) may still hold d
    uint64_t lo = 0, hi = h->num_records;
    unsigned char buf[DATASET_RECORD_SIZE];
    while (lo < hi)
    {
        uint64_t mid = lo + (hi - lo) / 2;
        long offset = DATASET_HEADER_SIZE + (long)mid * DATASET_RECORD_SIZE;
        if (fseek(f, offset, SEEK_SET) != 0 || fread(buf, 1, DATASET_RECORD_SIZE, f) != DATASET_RECORD_SIZE)
            return -1;
        uint64_t mid_d = read_uint(buf, 8);
        if (mid_d < d)
            lo = mid + 1;
        else if (mid_d > d)
            hi = mid;
        else
        {
            *a = (uint32_t)read_uint(buf + 8, 4);
            *b = (uint32_t)read_uint(buf + 12, 4);
            return 1;
        }
    }
    return 0;
}
