CC := clang
PROFDATA := llvm-profdata
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99

COMMON_SRC := src/forms.c src/dataset.c
COMMON_HDR := src/forms.h src/dataset.h src/tables.h


all: worker

worker: src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) src/worker.c $(COMMON_SRC) -lm -o $@

# The same worker, with profile-guided optimization: the instrumented binary is
# trained on PGO_TRAINING_CHUNK, which is one whole period of the wheels
# (WHEEL_SIZE = 7302006324653040, see make_tables.py), since a smaller chunk
# would mostly train on the d out of range. Training takes about an hour.
PGO_TRAINING_CHUNK := 1000374866477466480 1007676872802119519

worker-prof: src/worker.c $(COMMON_SRC) $(COMMON_HDR) worker.profdata
	$(CC) $(OPT_FLAGS) $(CFLAGS) -fprofile-instr-use=worker.profdata src/worker.c $(COMMON_SRC) -lm -o $@

worker.profdata: src/worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -fprofile-instr-generate src/worker.c $(COMMON_SRC) -lm -o worker-instr
	LLVM_PROFILE_FILE=worker.profraw ./worker-instr $(PGO_TRAINING_CHUNK) /dev/null > /dev/null
	$(PROFDATA) merge -o $@ worker.profraw
	rm -f worker-instr worker.profraw

src/tables.h: scripts/make_tables.py $(wildcard roots/*.txt)
	@-rm src/tables.h
	uv run scripts/make_tables.py --roots-dir roots --output $@

roots: scripts/compute_roots.sh scripts/compute_roots.py
	sh scripts/compute_roots.sh

lint:
	clang-format --style=Microsoft -i src/*.c src/forms.h src/dataset.h
	uvx ruff check --fix scripts/*.py

clean:
	-rm -f worker worker-prof worker.profdata src/tables.h

.PHONY: all lint clean roots
