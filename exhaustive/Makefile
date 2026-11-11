CC := clang
CC_FLAGS := -O3 -march=native -funroll-loops -std=c99 -Wall
# e.g. --block-n-periods 1024, see make_tables.py
MAKE_TABLES_FLAGS :=

NVCC := /usr/local/cuda/bin/nvcc
NVCC_FLAGS := -O3 -arch=native
CUDA_LIB := /usr/local/cuda/lib64

LIB := ../lib

OUT := out

COMMON_SRCS := $(LIB)/forms.c dataset.c
COMMON_HDRS := $(LIB)/forms.h dataset.h $(OUT)/tables.h

all: $(OUT)/worker $(OUT)/tables.npz $(OUT)/viewer

clean:
	-rm -rf $(OUT)

lint:
	clang-format --style=Microsoft -i *.c *.cu dataset.h sieve_gpu.h \
		$(LIB)/*.c $(LIB)/*.h
	uvx ruff check --fix *.py

$(OUT)/worker: worker.c $(COMMON_SRCS) $(COMMON_HDRS) sieve_gpu.h $(OUT)/sieve_gpu.o
	$(CC) $(CC_FLAGS) $(CFLAGS) -I$(LIB) -I$(OUT) worker.c $(COMMON_SRCS) \
		$(OUT)/sieve_gpu.o -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart \
		-lstdc++ -lm -o $@

# Shows the header and the number of records of a dataset file
$(OUT)/viewer: viewer.c dataset.c dataset.h $(LIB)/forms.h $(OUT)/tables.h
	@mkdir -p $(OUT)
	$(CC) $(CC_FLAGS) $(CFLAGS) -I$(LIB) -I$(OUT) viewer.c dataset.c -o $@

$(OUT)/sieve_gpu.o: sieve_gpu.cu sieve_gpu.h $(OUT)/tables.h
	$(NVCC) $(NVCC_FLAGS) -I$(OUT) -c sieve_gpu.cu -o $@

$(OUT)/tables.h $(OUT)/tables.npz &: make_tables.py
	@mkdir -p $(OUT)
	@-rm -f $(OUT)/tables.h $(OUT)/tables.npz
	uv run make_tables.py $(MAKE_TABLES_FLAGS) --output $(OUT)/tables.h \
		--npz $(OUT)/tables.npz

.PHONY: all lint clean
