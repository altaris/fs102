CC := clang
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99
OUT := out

COMMON_SRC := forms.c dataset.c
COMMON_HDR := forms.h dataset.h $(OUT)/tables.h


all: $(OUT)/libworker.so $(OUT)/tables.npz

$(OUT)/libworker.so: worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -shared -fPIC -I$(OUT) worker.c $(COMMON_SRC) -lm -o $@

$(OUT)/tables.h $(OUT)/tables.npz &: make_tables.py
	@mkdir -p $(OUT)
	@-rm -f $(OUT)/tables.h $(OUT)/tables.npz
	uv run make_tables.py --output $(OUT)/tables.h --npz $(OUT)/tables.npz

lint:
	clang-format --style=Microsoft -i *.c forms.h dataset.h
	uvx ruff check --fix *.py

clean:
	-rm -rf $(OUT)

.PHONY: all lint clean
