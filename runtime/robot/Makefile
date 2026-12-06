# The legs as an arm64 kernel image with no model (build/legs.img), and the same
# legs on the host with the image's math (build/legs_host), for comparing the two.
#   make                    both
# Needs clang, ld.lld and llvm-objcopy (as a generated project's `make image`).
CC ?= cc
LD_LLD ?= ld.lld
OBJCOPY ?= llvm-objcopy
P = ../platform
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla
CFLAGS ?= -O3 -mcpu=native
IMAGE_CC = $(CC) --target=aarch64-none-elf
IMAGE_FLAGS = -fno-asynchronous-unwind-tables -mno-outline-atomics
B = build
DEPS = legs.h legs_area.c gait.h $(P)/bb.h $(P)/rt.h

all: $(B)/legs.img $(B)/legs_host

$(B)/platform.o: $(P)/image/platform.c $(DEPS)
	@mkdir -p $(B)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -ffreestanding -mstrict-align -fno-stack-protector -I$(P) -I. \
	    -DM_NO_MODEL -DM_AREA_LEGS -DM_UART_BASE=0x9000000ul -c $(P)/image/platform.c -o $@

$(B)/rt.o: $(P)/rt.c $(P)/rt.h
	@mkdir -p $(B)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -ffreestanding -fno-stack-protector -fno-stack-check -c $(P)/rt.c -o $@

$(B)/boot.o: $(P)/image/boot_aarch64.S
	@mkdir -p $(B)
	$(IMAGE_CC) -DM_TEXT_OFFSET=0x200000 -c $< -o $@

$(B)/legs.elf: $(P)/image/image.ld $(B)/boot.o $(B)/platform.o $(B)/rt.o
	$(LD_LLD) -T $(P)/image/image.ld --defsym=M_LOAD_ADDR=0x40200000 --defsym=M_STACK_BYTES=0x100000 --defsym=M_CORES=1 \
	    --defsym=M_MAIN_STACK=0 -nostdlib --gc-sections --no-undefined -o $@ $(B)/boot.o $(B)/platform.o $(B)/rt.o

$(B)/legs.img: $(B)/legs.elf
	$(OBJCOPY) -O binary $< $@

# hosted, with rt.c's math in place of libm's: the same numbers as the image
$(B)/rt_host.o: $(P)/rt.c $(P)/rt.h
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) -ffreestanding -fno-stack-protector -fno-stack-check -c $(P)/rt.c -o $@

$(B)/legs_host: ../../tests/brain/legs_host.c $(DEPS) $(B)/rt_host.o
	$(CC) $(STRICT) $(CFLAGS) -DLEGS_RT -fno-builtin -o $@ ../../tests/brain/legs_host.c $(B)/rt_host.o

clean:
	rm -rf $(B)

.PHONY: all clean
