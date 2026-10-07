#ifndef DATASET_H
#define DATASET_H

/*
 * Witness dataset files, one per block of the worker. The header holds the
 * wheel size W (64 bits), the block index N (64 bits), and the number of odd
 * primes in P (8 bits); the type P test at 2 is always used. A block is 64
 * periods of the wheel, so block N is the d in [64 N W, 64 (N + 1) W - 1].
 * The body holds the records, each d (64 bits), a (32 bits) and b (32 bits):
 * a d with its witness (a, b, (b^2 + d) / 4a), or an FS d as (d, 0, 0). The d with a witness are the type E ones, and the
 * type P ones checked constructively: those below FAST_D_MIN, and those
 * reached when climbing a chain. They are the records of the d whose root is
 * in the block, the root being the first of d, its parent, its parent's
 * parent, ... that is not type Cq, where the parent of d is its quotient by
 * the largest q^2 of CLIMB_SQUARES (in tables.h) such that it has type Cq.
 * They are not in increasing order. The file ends with a trailer of 128 set
 * bits. All integers are unsigned, little-endian.
 */

#include <stdint.h>
#include <stdio.h>

void dataset_write_header(FILE *f, uint64_t wheel_size, uint64_t block, int num_primes);
void dataset_write_record(FILE *f, uint64_t d, uint32_t a, uint32_t b);
void dataset_write_trailer(FILE *f);

#endif
