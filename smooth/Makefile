CC := gcc
CC_FLAGS := -O3 -march=native -std=c17 -Wall -fopenmp

M4RI := m4ri
M4RI_LIB := $(M4RI)/.libs/libm4ri.a

OUT := out

SRCS := main.c matrix.c primes.c
HDRS := constants.h matrix.h primes.h

all: $(OUT)/smooth

clean:
	-rm -rf $(OUT)

lint:
	clang-format --style=Microsoft -i *.c *.h

$(OUT)/smooth: $(SRCS) $(HDRS) $(M4RI_LIB)
	@mkdir -p $(OUT)
	$(CC) $(CC_FLAGS) $(CFLAGS) -I$(M4RI) $(SRCS) $(M4RI_LIB) -lm -o $@

$(M4RI_LIB):
	@echo "$@ not found: build M4RI first, see README.md" >&2
	@exit 1

.PHONY: all clean lint
