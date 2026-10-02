CC := clang
PROFDATA := llvm-profdata
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99

COMMON_SRC := src/forms.c src/dataset.c
COMMON_HDR := src/forms.h src/dataset.h src/tables.h

WHEEL_PRIMES := 8
FILTER_PRIMES := 4

all: worker

worker: src/worker.c $(COMMON_SRC) $(COMMON_HDR) worker.profdata
	$(CC) $(OPT_FLAGS) $(CFLAGS) -fprofile-instr-use=worker.profdata src/worker.c $(COMMON_SRC) -lm -o $@

profile: worker.profdata

PGO_TRAINING_CHUNK := 500000000000000000 500000019999999999
worker.profdata: src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -fprofile-instr-generate src/worker.c $(COMMON_SRC) -lm -o worker-instr
	LLVM_PROFILE_FILE=worker.profraw ./worker-instr $(PGO_TRAINING_CHUNK) /dev/null > /dev/null
	$(PROFDATA) merge -o $@ worker.profraw
	rm -f worker-instr worker.profraw

src/tables.h: scripts/make_tables.py $(wildcard roots/*.txt)
	@-rm src/tables.h
	uv run scripts/make_tables.py --roots-dir roots --wheel-primes $(WHEEL_PRIMES) --filter-primes $(FILTER_PRIMES) --output $@

roots: scripts/compute_roots.sh scripts/compute_roots.py
	sh scripts/compute_roots.sh

lint:
	clang-format --style=Microsoft -i src/*.c src/forms.h src/dataset.h
	uvx ruff check --fix scripts/*.py

clean:
	-rm -f worker worker.profdata src/tables.h

.PHONY: lint clean roots profile
