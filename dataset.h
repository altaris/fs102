#ifndef DATASET_H
#define DATASET_H

/*
 * Witness dataset files, one per block of the worker. The header holds the
 * wheel modulus W (64 bits), the block index N (64 bits), and the number of odd
 * primes in P (8 bits); the type A_2 test is always used. A block is 64
 * periods of the wheel, so block N is the d in [64 N W, 64 (N + 1) W - 1].
 * The body holds the records, each d (128 bits), a (64 bits) and b (64 bits):
 * a d with its witness (a, b, (b^2 + d) / 4a), or an FS d as (d, 0, 0). The d
 * with a witness are the type E ones, and the type A ones checked
 * constructively: those below LARGE_D_MIN, and those reached when climbing a
 * chain. They are the records of the d whose root is in the block, the root
 * being the first of d, its parent, its parent's parent, ... that is not type
 * F_q, where the parent of d is its quotient by the largest q^2 of
 * CLIMB_SQUARES (in tables.h) such that it has type F_q. They are not in
 * increasing order. All integers are unsigned, little-endian. Older files end with a trailer, a
 * record of 256 set bits.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "forms.h"

void dataset_write_header(FILE *f, uint64_t wheel_modulus, uint64_t block, int n_primes);
void dataset_write_record(FILE *f, uint128_t d, uint64_t a, uint64_t b);

/**
 * @brief Read a header, as written by dataset_write_header().
 *
 * @return true, or false if the file ends before.
 */
bool dataset_read_header(FILE *f, uint64_t *wheel_modulus, uint64_t *block, int *n_primes);

/**
 * @brief Read a record, as written by dataset_write_record(): the trailer of
 *        older files reads as the record (2^128 - 1, 2^64 - 1, 2^64 - 1).
 *
 * @return true, or false if the file ends before.
 */
bool dataset_read_record(FILE *f, uint128_t *d, uint64_t *a, uint64_t *b);

#endif
