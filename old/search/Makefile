all: worker

worker: lint
	gcc -O3 -march=native -funroll-loops -std=c99 $(CFLAGS) worker.c -lm -o worker

lint:
	clang-format --style=Microsoft -i *.c
	uvx ruff check --fix

clean:
	rm -f worker

.PHONY: all lint clean
