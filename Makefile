CC := clang
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99
OUT := out

COMMON_SRC := forms.c dataset.c
COMMON_HDR := forms.h dataset.h $(OUT)/tables.h


all: $(OUT)/worker

$(OUT)/worker: worker.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(OPT_FLAGS) $(CFLAGS) -I$(OUT) worker.c $(COMMON_SRC) -lm -o $@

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
