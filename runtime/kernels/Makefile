# Kernel tests: every SIMD kernel against the generic C kernel on random inputs,
# including sizes that are not multiples of the SIMD width.
CC ?= cc
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla

test: build/test_kernels
	./build/test_kernels

build/test_kernels: test_kernels.c generic.c neon.c
	@mkdir -p build
	$(CC) $(STRICT) -O3 -mcpu=native test_kernels.c -o $@ -lm

clean:
	rm -rf build

.PHONY: test clean
