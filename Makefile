CC := clang
PROFDATA := llvm-profdata
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99
OUT := out

COMMON_SRC := forms.c dataset.c
COMMON_HDR := forms.h dataset.h $(OUT)/tables.h


all: $(OUT)/worker

$(OUT)/worker: worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -I$(OUT) worker.c $(COMMON_SRC) -lm -o $@

# The same worker, with profile-guided optimization: the instrumented binary is
# trained on PGO_TRAINING_CHUNK, which is one whole block of the worker
# (BLOCK_SIZE = 308060912839680, see make_tables.py), since a smaller chunk
# would mostly train on the d out of range.
PGO_TRAINING_CHUNK := 1000273783990440960 1000581844903280639

$(OUT)/worker-prof: worker.c $(COMMON_SRC) $(COMMON_HDR) $(OUT)/worker.profdata
	$(CC) $(OPT_FLAGS) $(CFLAGS) -I$(OUT) -fprofile-instr-use=$(OUT)/worker.profdata worker.c $(COMMON_SRC) -lm -o $@

$(OUT)/worker.profdata: worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -I$(OUT) -fprofile-instr-generate worker.c $(COMMON_SRC) -lm -o $(OUT)/worker-instr
	LLVM_PROFILE_FILE=$(OUT)/worker.profraw $(OUT)/worker-instr $(PGO_TRAINING_CHUNK) /dev/null > /dev/null
	$(PROFDATA) merge -o $@ $(OUT)/worker.profraw
	rm -f $(OUT)/worker-instr $(OUT)/worker.profraw

$(OUT)/tables.h: make_tables.py
	@mkdir -p $(OUT)
	@-rm -f $@
	uv run make_tables.py --output $@

lint:
	clang-format --style=Microsoft -i *.c forms.h dataset.h
	uvx ruff check --fix *.py

clean:
	-rm -rf $(OUT)

.PHONY: all lint clean
