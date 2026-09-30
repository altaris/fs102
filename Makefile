CC := gcc
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99

# Code shared by both executables, compiled into each of them
COMMON_SRC := src/forms.c src/dataset.c
COMMON_HDR := src/forms.h src/dataset.h src/tables.h

all: worker witness

worker: src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/worker.c $(COMMON_SRC) -lm -o $@

witness: src/witness.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/witness.c $(COMMON_SRC) -lm -o $@

# The square roots mod each prime, committed: `make roots` regenerates them
ROOT_FILES := $(wildcard roots/*.txt)

# The wheel is built over the 8 smallest primes (3 .. 23), and the next 4
# (29 31 37 41) are checked with one lookup. tables.h depends on the Makefile
# so that changing these rebuilds it.
src/tables.h: scripts/make_tables.py $(ROOT_FILES) Makefile
	-rm src/tables.h
	uv run scripts/make_tables.py --roots-dir roots --wheel-primes 8 --filter-primes 4 --output $@

roots: scripts/compute_roots.sh scripts/compute_roots.py
	sh scripts/compute_roots.sh

lint:
	clang-format --style=Microsoft -i src/*.c src/forms.h src/dataset.h
	uvx ruff check --fix scripts/*.py

clean:
	rm -f worker witness src/tables.h

.PHONY: all lint clean roots
