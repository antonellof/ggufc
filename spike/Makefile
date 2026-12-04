# Spike build.
#   make WTYPE=f32|q8_0 KERNELS=generic|neon [DUMP=1]
# Weights come from build/$(WTYPE)/ (written by dump.py).
WTYPE   ?= f32
KERNELS ?= generic
DUMP    ?= 0
CC      ?= cc

STRICT  = -std=c99 -Wall -Wextra -Wpedantic -Werror
OPT     = -O3 -mcpu=native
WDIR    = build/$(WTYPE)
VARIANT = $(WTYPE)-$(KERNELS)$(if $(filter 1,$(DUMP)),-dump,)
ODIR    = build/bin/$(VARIANT)
DEFS    = $(if $(filter neon,$(KERNELS)),-DSPIKE_NEON,) $(if $(filter 1,$(DUMP)),-DLOGITS_DUMP,)

BIN = $(ODIR)/spike

all: $(BIN)

$(ODIR)/model.o: smollm2_135m.c model.h kernels_generic.c $(wildcard kernels_neon.c) $(WDIR)/weights_layout.h
	@mkdir -p $(ODIR)
	$(CC) $(STRICT) $(OPT) $(DEFS) -I$(WDIR) -I. -c smollm2_135m.c -o $@

$(ODIR)/main.o: main.c model.h $(WDIR)/weights_layout.h
	@mkdir -p $(ODIR)
	$(CC) $(STRICT) $(OPT) $(DEFS) -I$(WDIR) -I. -c main.c -o $@

$(ODIR)/weights.o: weights.S $(WDIR)/weights.bin
	@mkdir -p $(ODIR)
	$(CC) -DWEIGHTS_BIN='"$(WDIR)/weights.bin"' -c weights.S -o $@

$(BIN): $(ODIR)/model.o $(ODIR)/main.o $(ODIR)/weights.o
	$(CC) -o $@ $^ -lm

test_kernels: test_kernels.c kernels_generic.c $(wildcard kernels_neon.c)
	@mkdir -p build/bin
	$(CC) $(STRICT) $(OPT) -I. test_kernels.c -o build/bin/test_kernels -lm
	./build/bin/test_kernels

clean:
	rm -rf build/bin

.PHONY: all clean test_kernels
