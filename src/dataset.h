#ifndef DATASET_H
#define DATASET_H

/*
 * Witness dataset files. The header holds d_min, d_max (64 bits each) and the
 * number of odd primes in P (8 bits); the type P test at 2 is always used. The
 * body holds the records, each d (64 bits), a (32 bits) and b (32 bits): a d
 * with its witness (a, b, (b^2 + d) / 4a), or an FS d as (d, 0, 0). The d with
 * a witness are the type E ones, and the type P ones checked constructively:
 * those below FAST_D_MIN, and those reached when climbing a chain. They are the records of the
 * d whose chain starts in [d_min, d_max], the start of the chain being the
 * first of d, d / 4, d / 16, ... that is not type C2. They are not in
 * increasing order. The file ends with a trailer of 128 set bits. All integers
 * are unsigned, little-endian.
 */

#include <stdint.h>
#include <stdio.h>

void dataset_write_header(FILE *f, uint64_t d_min, uint64_t d_max, int num_primes);
void dataset_write_record(FILE *f, uint64_t d, uint32_t a, uint32_t b);
void dataset_write_trailer(FILE *f);

#endif
