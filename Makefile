CC := clang
OPT_FLAGS := -O3 -march=native -funroll-loops -std=c99
NVCC := /usr/local/cuda/bin/nvcc
NVCC_FLAGS := -O3 -arch=native
CUDA_LIB := /usr/local/cuda/lib64
OUT := out

COMMON_SRC := forms.c dataset.c
COMMON_HDR := forms.h dataset.h $(OUT)/tables.h


all: $(OUT)/worker

$(OUT)/worker: worker.c $(COMMON_SRC) $(COMMON_HDR) sieve_gpu.h $(OUT)/sieve_gpu.o
	$(CC) $(OPT_FLAGS) $(CFLAGS) -I$(OUT) worker.c $(COMMON_SRC) $(OUT)/sieve_gpu.o \
		-L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lstdc++ -lm -o $@

$(OUT)/sieve_gpu.o: sieve_gpu.cu sieve_gpu.h $(OUT)/tables.h
	$(NVCC) $(NVCC_FLAGS) -I$(OUT) -c sieve_gpu.cu -o $@

$(OUT)/tables.h: make_tables.py
	@mkdir -p $(OUT)
	@-rm -f $@
	uv run make_tables.py --output $@

lint:
	clang-format --style=Microsoft -i *.c *.cu forms.h dataset.h sieve_gpu.h
	uvx ruff check --fix *.py

clean:
	-rm -rf $(OUT)

.PHONY: all lint clean
