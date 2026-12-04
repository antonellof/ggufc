# Tier 0 fast path experiment.
#   make            generate tables (needs out/lr_model.npz from tier0.py) and build
#   make check      C == Python on the whole test split
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla
OPT    = -O2
PY     = ../../.venv/bin/python -W ignore

all: build/fastpath_check build/bench_fastpath

fastpath_model.h: emit_c.py out/lr_model.npz
	$(PY) emit_c.py

build/fastpath.o: fastpath.c fastpath.h fastpath_model.h
	@mkdir -p build
	$(CC) $(STRICT) $(OPT) -c fastpath.c -o $@

build/fastpath_check: fastpath_check.c build/fastpath.o
	$(CC) $(STRICT) $(OPT) fastpath_check.c build/fastpath.o -o $@ -lm

build/bench_fastpath: bench_fastpath.c build/fastpath.o
	$(CC) $(STRICT) $(OPT) bench_fastpath.c build/fastpath.o -o $@ -lm

check: build/fastpath_check
	$(PY) check_c.py

clean:
	rm -rf build

.PHONY: all check clean

# LLM forward latency with the spike (Q8_0, NEON), built from spike/ sources.
SPIKE = ../../spike
build/tier1_latency: tier1_latency.c $(SPIKE)/smollm2_135m.c $(SPIKE)/build/bin/q8_0-neon/weights.o
	@mkdir -p build
	$(CC) $(STRICT) -O3 -mcpu=native -DSPIKE_NEON -I$(SPIKE)/build/q8_0 -I$(SPIKE) tier1_latency.c $(SPIKE)/smollm2_135m.c $(SPIKE)/build/bin/q8_0-neon/weights.o -o $@ -lm
