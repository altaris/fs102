CC := gcc
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99

# Code shared by both executables, compiled into each of them
COMMON_SRC := src/forms.c src/dataset.c
COMMON_HDR := src/forms.h src/dataset.h src/tables.h

all: worker witness

worker: lint src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/worker.c $(COMMON_SRC) -lm -o $@

witness: lint src/witness.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/witness.c $(COMMON_SRC) -lm -o $@

src/tables.h: scripts/make_tables.py
	-rm src/tables.h
	uv run scripts/make_tables.py --output $@

lint:
	clang-format --style=Microsoft -i src/*.c src/forms.h src/dataset.h
	uvx ruff check --fix scripts/*.py

clean:
	rm -f worker witness src/tables.h

.PHONY: all lint clean
