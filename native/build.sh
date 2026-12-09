#!/bin/sh
# Builds the engine binaries bundled with the integration:
#   custom_components/local_voice/bin/<arch>/lvasr     speech recognition (tinyasr, GPL-3.0)
#   custom_components/local_voice/bin/<arch>/xrealtts  speech synthesis (Silero v5.6 engine, MIT)
# for x86_64 and aarch64 Linux as static musl executables (they run in the Home Assistant
# container, Home Assistant OS, or any glibc/musl Linux).
#
#   ./native/build.sh           both architectures
#   ./native/build.sh --host    native build for the machine you are on (for tests), into native/host/
#
# Needs: rustup + cargo, zig, git. TINYASR=/path/to/checkout to use an existing tinyasr checkout.
set -eu
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
TINYASR_REV=5144cc9dc6251fc6f451d59f3431e1664ab07fc3
T=${TINYASR:-$ROOT/native/.tinyasr}
if [ ! -d "$T" ]; then
    git clone -q https://github.com/dkaraush/tinyasr "$T"
    git -C "$T" checkout -q "$TINYASR_REV"
fi

strip_bin() {
    llvm-strip "$1" 2>/dev/null || /opt/homebrew/opt/llvm/bin/llvm-strip "$1" 2>/dev/null || strip "$1" 2>/dev/null || true
}

if [ "${1:-}" = "--host" ]; then
    mkdir -p host
    (cd "$T" && cargo build -q --release --lib --features c-api)
    cc -O2 -Wall -Wextra -I"$T/include" lvasr.c "$T/target/release/libtinyasr.a" -lpthread -lm -o host/lvasr
    cc -O3 -std=c99 -Wall -Wextra xrealtts/xrealtts.c -lm -lpthread -o host/xrealtts 2>/dev/null
    ls -la host
    exit 0
fi

for ARCH in x86_64 aarch64; do
    case $ARCH in
        x86_64) RT=x86_64-unknown-linux-musl; ZT=x86_64-linux-musl; CPU=x86_64_v2 ;;
        aarch64) RT=aarch64-unknown-linux-musl; ZT=aarch64-linux-musl; CPU=generic ;;
    esac
    OUT=$ROOT/custom_components/local_voice/bin/$ARCH
    mkdir -p "$OUT"
    rustup target add "$RT" >/dev/null 2>&1
    (cd "$T" && cargo build -q --release --lib --features c-api --target "$RT")
    zig cc -target "$ZT" -O2 -Wall -Wextra -I"$T/include" lvasr.c "$T/target/$RT/release/libtinyasr.a" \
        -lunwind -lpthread -lm -static -o "$OUT/lvasr"
    # x86-64-v2 (SSE4.2, no AVX): every Intel/AMD CPU since about 2009, 30% faster than plain x86-64
    zig cc -target "$ZT" -mcpu=$CPU -O3 -std=c99 xrealtts/xrealtts.c -lm -lpthread -static \
        -o "$OUT/xrealtts" 2>/dev/null
    strip_bin "$OUT/lvasr"
    strip_bin "$OUT/xrealtts"
    chmod 755 "$OUT/lvasr" "$OUT/xrealtts"
done
ls -la "$ROOT"/custom_components/local_voice/bin/*
