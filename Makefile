# Number of odd primes in tables.h (53: 3 .. 251)
NUM_PRIMES ?= 53

CC := gcc
# Extra flags can still be passed with make CFLAGS=...
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99

# Code shared by both executables, compiled into each of them
COMMON_SRC := src/forms.c src/dataset.c
COMMON_HDR := src/forms.h src/dataset.h src/tables.h

all: worker witness

worker: lint src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/worker.c $(COMMON_SRC) -lm -o $@

witness: lint src/witness.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/witness.c $(COMMON_SRC) -lm -o $@

src/tables.h: scripts/make_tables.py primes.txt
	-rm src/tables.h
	uv run scripts/make_tables.py $(NUM_PRIMES) --primes-file primes.txt --output $@

lint:
	clang-format --style=Microsoft -i src/*.c src/forms.h src/dataset.h
	uvx ruff check --fix scripts/*.py

clean:
	rm -f worker witness src/tables.h

.PHONY: all lint clean
