#!/bin/sh
# Builds everything into build/:  ./build.sh [engine|server|test]   (no argument: engine and server)
#   engine  build/libengine.so     needs nvcc (CUDA 13), set NVCC if it is not on the PATH
#   server  build/qwen4-spark      needs cargo; the crates are fetched from crates.io on the first build
#   test    build/engine_test and the unit tests of the server (neither needs a model; engine_test does when it is run)
set -eu
cd "$(dirname "$0")"
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
FLAGS="-std=c++17 -O3 -use_fast_math --gpu-architecture=compute_121a --gpu-code=sm_121a -Xcudafe --diag_suppress=177 -Xcudafe --diag_suppress=550 -Xcompiler -fopenmp"
mkdir -p build
export ENGINE_DIR="$PWD/build" CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/server/target}"

engine() { "$NVCC" $FLAGS -shared -Xcompiler -fPIC,-O2 -o build/libengine.so engine/engine.cu -lgomp; }
server() {
  [ -f build/libengine.so ] || engine
  cargo build --release --locked --manifest-path server/Cargo.toml
  cp "$CARGO_TARGET_DIR/release/qwen4-spark" build/
}
tests() {
  [ -f build/libengine.so ] || engine
  "$NVCC" $FLAGS -o build/engine_test tests/engine_test.cu -lgomp
  LD_LIBRARY_PATH="$PWD/build" cargo test --release --locked --manifest-path server/Cargo.toml
}
case "${1:-all}" in
  engine) engine ;;
  server) server ;;
  test) tests ;;
  all) engine; server ;;
  *) echo "usage: $0 [engine|server|test]" >&2; exit 1 ;;
esac
