#!/bin/sh
# Builds a minimal arm64 Linux kernel for the boot path benchmark (bench/image.py with
# LINUX_KERNEL): allnoconfig + bench/linux/minimal.config, in a Debian container.
#   bench/linux/kernel.sh <out dir> [version]     -> <out dir>/Image
set -eu
O=$(cd "${1:?out dir}" && pwd); V=${2:-6.12}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$O/linux-$V.tar.xz" ] || curl -sfL -o "$O/linux-$V.tar.xz" "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-$V.tar.xz"
cp "$HERE/minimal.config" "$O/minimal.config"
docker run --rm -v "$O:/w" -w /w debian:trixie sh -c "
  apt-get -qq update >/dev/null && apt-get -qq install -y build-essential flex bison bc xz-utils >/dev/null &&
  rm -rf src && mkdir src && tar -xJf linux-$V.tar.xz -C src --strip-components=1 && cd src &&
  KCONFIG_ALLCONFIG=/w/minimal.config make -s ARCH=arm64 allnoconfig &&
  make -s ARCH=arm64 -j\$(nproc) Image && cp arch/arm64/boot/Image /w/Image && cp .config /w/config"
ls -l "$O/Image"
