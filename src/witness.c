#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "forms.h"

/**
 * @brief Parse a decimal discriminant magnitude, rejecting anything else.
 *
 * @return true on success.
 */
static bool parse_d(const char *s, uint64_t *d)
{
    if (*s < '0' || *s > '9') // strtoull would accept a sign or spaces
        return false;
    char *end;
    errno = 0;
    *d = strtoull(s, &end, 10);
    return errno == 0 && *end == '\0';
}

/**
 * Print a witness (a, b, c) for the discriminant -d, read from or recomputed
 * with the dataset chunk covering d.
 *
 * Exit status: 0 and "a b c" on stdout if d has a witness, 2 if d is fully
 * symmetric, 1 on errors.
 */
int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        fprintf(stderr, "Usage: %s <d> <chunk>\n", argv[0]);
        return 1;
    }

    uint64_t d;
    if (!parse_d(argv[1], &d) || d > D_MAX_LIMIT)
    {
        fprintf(stderr, "d must be an integer in [0, %" PRIu64 "]\n", D_MAX_LIMIT);
        return 1;
    }
    if (d == 0 || d % 4 == 1 || d % 4 == 2)
    {
        fprintf(stderr, "%" PRIu64 " is not a discriminant magnitude: must be positive and 0 or 3 mod 4\n", d);
        return 1;
    }

    const char *chunk = argv[2];
    FILE *f = fopen(chunk, "rb");
    if (f == NULL)
    {
        perror(chunk);
        return 1;
    }
    DatasetHeader h;
    const char *error = dataset_read_header(f, &h);
    if (error != NULL)
    {
        fprintf(stderr, "%s: %s\n", chunk, error);
        return 1;
    }
    if (d < h.d_min || d > h.d_max)
    {
        fprintf(stderr, "%s covers [%" PRIu64 ", %" PRIu64 "], not %" PRIu64 "\n", chunk, h.d_min, h.d_max, d);
        return 1;
    }
    // Type P witnesses are only recomputed right with the same primes
    if (h.num_primes != forms_num_primes())
    {
        fprintf(stderr, "%s was built with %d primes, this program with %d\n", chunk, h.num_primes, forms_num_primes());
        return 1;
    }

    uint32_t a, b;
    int found = dataset_find_record(f, &h, d, &a, &b);
    fclose(f);
    if (found < 0)
    {
        fprintf(stderr, "%s: read error\n", chunk);
        return 1;
    }

    Form w;
    if (found && a == 0 && b != 0)
    {
        fprintf(stderr, "%s: (%" PRIu64 ", 0, %" PRIu32 ") is not a valid record\n", chunk, d, b);
        return 1;
    }
    if (found && a == 0)
    {
        fprintf(stderr, "%" PRIu64 " is fully symmetric: it has no witness\n", d);
        return 2;
    }
    if (found)
    {
        w.a = a;
        w.b = b;
        w.c = (int64_t)(((uint64_t)b * b + d) / (4 * (uint64_t)a));
    }
    else if (!has_type_p_witness(d, &w))
    {
        fprintf(stderr, "%s has no record for %" PRIu64 ", which is not type P\n", chunk, d);
        return 1;
    }
    if (!is_witness(d, w)) // e.g. a corrupted record
    {
        fprintf(stderr, "%s: (%" PRId64 ", %" PRId64 ", %" PRId64 ") is not a witness for %" PRIu64 "\n", chunk, w.a,
                w.b, w.c, d);
        return 1;
    }

    printf("%" PRId64 " %" PRId64 " %" PRId64 "\n", w.a, w.b, w.c);
    return 0;
}
