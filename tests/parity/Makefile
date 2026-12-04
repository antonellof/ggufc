# Builds the reference harness against a llama.cpp checkout built with
#   cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=OFF
LLAMA_DIR ?= $(HOME)/Dev/ggufc-ref/llama.cpp
B = $(LLAMA_DIR)/build-cpu
LIBS = $(B)/src/libllama.a $(B)/ggml/src/libggml.a $(B)/ggml/src/libggml-cpu.a $(B)/ggml/src/libggml-base.a
FRAMEWORKS = $(if $(filter Darwin,$(shell uname)),-framework Accelerate -framework Foundation,)

llama_logits: llama_logits.c $(LIBS)
	cc -O2 -Wall -Wno-deprecated-declarations -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include -c llama_logits.c -o llama_logits.o
	c++ -o $@ llama_logits.o $(LIBS) $(FRAMEWORKS) -lpthread

# Same commit built with -DGGML_CPU_REPACK=OFF in build-norepack: the second valid
# kernel configuration that measures llama.cpp's agreement with itself.
NB = $(LLAMA_DIR)/build-norepack
NLIBS = $(NB)/src/libllama.a $(NB)/ggml/src/libggml.a $(NB)/ggml/src/libggml-cpu.a $(NB)/ggml/src/libggml-base.a

llama_logits_norepack: llama_logits.c $(NLIBS)
	cc -O2 -Wall -Wno-deprecated-declarations -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include -c llama_logits.c -o llama_logits_nr.o
	c++ -o $@ llama_logits_nr.o $(NLIBS) $(FRAMEWORKS) -lpthread
	rm -f llama_logits_nr.o

# Reference tokenizer for tok_compare.py
llama_tokenize: llama_tokenize.c $(LIBS)
	cc -O2 -Wall -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include -c llama_tokenize.c -o llama_tokenize.o
	c++ -o $@ llama_tokenize.o $(LIBS) $(FRAMEWORKS) -lpthread
	rm -f llama_tokenize.o

clean:
	rm -f llama_logits llama_logits_norepack llama_tokenize llama_logits.o
