# Number of odd primes in tables.h (53: 3 .. 251)
NUM_PRIMES ?= 53

all: worker

worker: lint src/worker.c src/tables.h
	gcc -O3 -march=native -funroll-loops -std=c99 $(CFLAGS) src/worker.c -lm -o worker

src/tables.h: scripts/make_tables.py primes.txt
	-rm src/tables.h
	uv run scripts/make_tables.py $(NUM_PRIMES) --primes-file primes.txt --output $@

lint:
	clang-format --style=Microsoft -i src/*.c
	uvx ruff check --fix scripts/*.py

clean:
	rm -f worker src/tables.h

.PHONY: all lint clean
