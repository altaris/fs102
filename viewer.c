#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "dataset.h"
#include "tables.h"

/**
 * @brief Print x in decimal
 *
 * printf does not support uint128_t...
 */
static void print_uint128(uint128_t x)
{
    char digits[40];
    int n = 0;
    do
    {
        digits[n++] = (char)('0' + (int)(x % 10));
        x /= 10;
    } while (x > 0);
    while (n > 0)
        putchar(digits[--n]);
}

/**
 * @brief Print a record: d and its witness (a, b, c) with c = (b^2 + d) / 4a,
 *        or d and FS for an FS record (d, 0, 0).
 *
 * For example
 *
 *      2616790995005133539803 (263, 193, 2487443911601838001)
 *
 * or
 *
 *      3 FS
 */
static void print_record(uint128_t d, uint64_t a, uint64_t b)
{
    print_uint128(d);
    if (a == 0)
    {
        printf(" FS\n");
        return;
    }
    printf(" (%" PRIu64 ", %" PRIu64 ", ", a, b);
    print_uint128(((uint128_t)b * b + d) / (4 * (uint128_t)a));
    printf(")\n");
}

/**
 * @brief Show the header of a dataset file, its records, and their number.
 *
 * Every line that is not a record starts with "#", so that tools can skip
 * them, e.g. grep -v '^#'. For example
 *
 *      # Wheel modulus : 313986271960080720
 *      # Odd primes    : 53
 *      # Block size    : 20095121405445166080
 *      # Block index   : 130
 *      # Lower bound   : 2612365782707871590400
 *      # Upper bound   : 2632460904113316756479
 *      2614050564704503636420 (277, 132, 2359251412188180193)
 *      2618834542949501856532 (257, 214, 2547504419211577726)
 *      2616790995005133539803 (263, 193, 2487443911601838001)
 *      2617180678828627055508 (257, 200, 2545895601973372661)
 *      2629071487490119420728 (263, 54, 2499117383545740897)
 *      2626521156112178838027 (269, 87, 2441004791925816771)
 *      2620424843276225453812 (269, 182, 2435339073676789486)
 *      2615355188616770369400 (25, 20, 26153551886167703698)
 *      2615648381251470330472 (257, 22, 2544405040127889427)
 *      ...
 *      2623627091109221630563 (269, 163, 2438315140436079607)
 *      2613778056365041128292 (257, 72, 2542585657942647017)
 *      2617321847229501481155 (269, 177, 2432455248354555309)
 *      # Number of records: 1904
 *
 */
int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        fprintf(stderr, "Usage: %s <block.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (f == NULL)
    {
        perror(argv[1]);
        return 1;
    }

    uint64_t wheel_modulus, block;
    int n_primes;
    if (!dataset_read_header(f, &wheel_modulus, &block, &n_primes))
    {
        fprintf(stderr, "%s: error reading header\n", argv[1]);
        return 1;
    }

    if (wheel_modulus != WHEEL_MODULUS)
    {
        fprintf(stderr,
                "%s: the file has the wheel modulus %" PRIu64 ", but this viewer was built for %" PRIu64
                ": rebuild it with the matching tables\n",
                argv[1], wheel_modulus, (uint64_t)WHEEL_MODULUS);
        return 1;
    }
    const uint128_t block_size = (uint128_t)BLOCK_N_PERIODS * wheel_modulus;

    printf("# Wheel modulus : %" PRIu64 "\n", wheel_modulus);
    printf("# Odd primes    : %d\n", n_primes);
    printf("# Block size    : ");
    print_uint128(block_size);
    printf("\n");
    printf("# Block index   : %" PRIu64 "\n", block);
    printf("# Lower bound   : ");
    print_uint128(block * block_size);
    printf("\n");
    printf("# Upper bound   : ");
    print_uint128((block + 1) * block_size - 1);
    printf("\n");

    uint64_t n_records = 0;
    uint128_t d;
    uint64_t a, b;
    while (dataset_read_record(f, &d, &a, &b))
    {
        // Backwards compatibility: some block files have an all-1's trailer at
        // the end of the file
        if (d == ~(uint128_t)0 && a == UINT64_MAX && b == UINT64_MAX)
            break;
        print_record(d, a, b);
        ++n_records;
    }
    fclose(f);

    printf("# Number of records: %" PRIu64 "\n", n_records);
    return 0;
}
