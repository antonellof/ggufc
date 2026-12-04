#!/bin/sh
# Builds the Linux + llama.cpp side of bench/image.py: a static llama.cpp for
# aarch64-linux-musl (zig as the cross compiler), the init of bench/linux/init.c and the
# initramfs with the model and the chat-formatted question.
#   bench/linux/build.sh <out dir> <model.gguf> <prompt.txt> <threads> [n_gen]
# prompt.txt: the question in the model's chat format, as the compiled model sees it
# (check with llama-tokenize that the token count equals the image's n_prompt).
# Then: LINUX_KERNEL=<arm64 Image> LINUX_INITRD=<out dir>/initramfs.cpio python3 bench/image.py <dir>
# The kernel used for the results: Debian trixie's arm64 installer kernel
# (dists/trixie/main/installer-arm64/current/images/netboot/debian-installer/arm64/linux).
set -eu
O=${1:?out dir}; MODEL=${2:?model}; PROMPT=${3:?prompt}; T=${4:?threads}; N=${5:-128}
LLAMA_DIR=${LLAMA_DIR:-$HOME/Dev/ggufc-ref/llama.cpp}
OBJCOPY=${OBJCOPY:-llvm-objcopy}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O/zig"
# zig rejects -march=armv8.2-a+...: pass the CPU instead (dotprod and fp16, as the host)
for t in cc c++; do
    printf '#!/bin/sh\nfor a; do shift; case "$a" in -march=*|-mcpu=*) ;; *) set -- "$@" "$a";; esac; done\nexec zig %s -target aarch64-linux-musl -mcpu=cortex_a76 "$@"\n' $t > "$O/zig/$t"
done
printf '#!/bin/sh\nexec zig ar "$@"\n' > "$O/zig/ar"
printf '#!/bin/sh\nexec zig ranlib "$@"\n' > "$O/zig/ranlib"
chmod +x "$O/zig/"*
B=$LLAMA_DIR/build-linux-arm64
[ -x "$B/bin/llama-completion" ] || {
    cmake -S "$LLAMA_DIR" -B "$B" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DCMAKE_C_COMPILER="$O/zig/cc" -DCMAKE_CXX_COMPILER="$O/zig/c++" -DCMAKE_AR="$O/zig/ar" -DCMAKE_RANLIB="$O/zig/ranlib" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_EXE_LINKER_FLAGS=-static >/dev/null
    cmake --build "$B" --target llama-completion -j 6 >/dev/null
}
"$OBJCOPY" --strip-all "$B/bin/llama-completion" "$O/llama-completion"
zig cc -target aarch64-linux-musl -O2 -static -Wall -o "$O/init" "$HERE/init.c"
"$OBJCOPY" --strip-all "$O/init"
python3 "$HERE/initramfs.py" "$O/initramfs.cpio" "$O/init" "$O/llama-completion" "$MODEL" "$PROMPT" "$T" "$N"
