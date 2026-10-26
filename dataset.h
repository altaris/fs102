#ifndef DATASET_H
#define DATASET_H

/*
 * Witness dataset files, one per block of the worker. The header holds the
 * parameters of the worker: the wheel modulus W (64 bits), the number of
 * periods of the wheel per block (64 bits), and the number of sieve primes
 * (8 bits). They determine the others (see make_tables.py): the factors of W
 * give the wheel primes, which are 2 and the smallest odd primes, and their
 * exponents, which give CLIMB_SQUARES; the sieve primes are the next odd
 * primes, so P is the odd wheel primes and the sieve primes, which gives
 * MAX_PRIME and LARGE_D_MIN. With B = periods * W, block N is the d in
 * [N B, (N + 1) B - 1]; N is not in the header, but in the file name.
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

// The read functions return false if the file ends before a full header or
// record.
bool dataset_read_header(FILE *f, uint64_t *wheel_modulus, uint64_t *n_periods, int *n_sieve_primes);
void dataset_write_header(FILE *f, uint64_t wheel_modulus, uint64_t n_periods, int n_sieve_primes);
bool dataset_read_record(FILE *f, uint128_t *d, uint64_t *a, uint64_t *b);
void dataset_write_record(FILE *f, uint128_t d, uint64_t a, uint64_t b);

#endif
