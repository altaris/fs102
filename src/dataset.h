#ifndef DATASET_H
#define DATASET_H

/*
 * Witness dataset files. The header holds d_min, d_max (64 bits each) and the
 * number of primes in P (8 bits). The body holds the records, each d (64
 * bits), a (32 bits) and b (32 bits), in increasing order of d: a type E d with
 * its witness (a, b, (b^2 + d) / 4a), or an FS d as (d, 0, 0). The file ends
 * with a trailer of 128 set bits. All integers are unsigned, little-endian.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#define DATASET_HEADER_SIZE 17
#define DATASET_RECORD_SIZE 16

typedef struct
{
    uint64_t d_min, d_max;
    int num_primes;
    uint64_t num_records; // not counting the trailer
} DatasetHeader;

void dataset_write_header(FILE *f, uint64_t d_min, uint64_t d_max, int num_primes);
void dataset_write_record(FILE *f, uint64_t d, uint32_t a, uint32_t b);
void dataset_write_trailer(FILE *f);

/**
 * @brief Read the header of a complete dataset file.
 *
 * @return NULL on success, else a description of what is wrong.
 */
const char *dataset_read_header(FILE *f, DatasetHeader *h);

/**
 * @brief Binary search the record of d.
 *
 * @param h As read by dataset_read_header().
 * @param a, b Set to the record's a and b if it is found.
 * @return 1 if found, 0 if there is no record for d, -1 on a read error.
 */
int dataset_find_record(FILE *f, const DatasetHeader *h, uint64_t d, uint32_t *a, uint32_t *b);

#endif
