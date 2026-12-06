# Tests of the freestanding set (rt.c compiled with its symbols renamed, against libm)
# and of the blackboard (bb.h) under concurrent writers and readers.
CC ?= cc
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla
REN = -Dmemcpy=m_rt_memcpy -Dmemmove=m_rt_memmove -Dmemset=m_rt_memset -Dstrlen=m_rt_strlen -Dexpf=m_rt_expf \
      -Dsqrtf=m_rt_sqrtf -Dfabsf=m_rt_fabsf -Dnearbyintf=m_rt_nearbyintf \
      -Dsinf=m_rt_sinf -Dcosf=m_rt_cosf -Derff=m_rt_erff -Dlog10f=m_rt_log10f -Datan2f=m_rt_atan2f -Dacosf=m_rt_acosf

test: build/test_rt build/test_bb
	./build/test_rt
	./build/test_bb

build/rt_renamed.o: rt.c rt.h
	@mkdir -p build
	$(CC) $(STRICT) -O2 -ffreestanding $(REN) -c rt.c -o $@

build/test_rt: test_rt.c build/rt_renamed.o
	$(CC) $(STRICT) -O2 test_rt.c build/rt_renamed.o -o $@ -lm

build/test_bb: test_bb.c bb.h
	@mkdir -p build
	$(CC) $(STRICT) -O2 test_bb.c -o $@

clean:
	rm -rf build

.PHONY: test clean
