# Kernel tests: every SIMD kernel against the generic C kernel on random inputs,
# including sizes that are not multiples of the SIMD width.
CC ?= cc
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla
# the build host's CPU; CI names the features when the compiler does not detect them
ARCH ?= -mcpu=native

test: build/test_kernels
	./build/test_kernels

build/test_kernels: test_kernels.c generic.c neon.c
	@mkdir -p build
	$(CC) $(STRICT) -O3 $(ARCH) test_kernels.c -o $@ -lm

clean:
	rm -rf build

.PHONY: test clean
