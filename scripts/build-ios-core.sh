#!/usr/bin/env bash
# Build ba-ffi for iOS device, iOS Simulator and macOS (for `swift test`), generate the
# Swift bindings, and package core/swift/BaCore/BaFFI.xcframework.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
export IPHONEOS_DEPLOYMENT_TARGET=18.0 MACOSX_DEPLOYMENT_TARGET=14.0

TARGETS=(aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin)
for t in "${TARGETS[@]}"; do
  cargo build -p ba-ffi --release --lib --target "$t"
done

PKG=swift/BaCore
GEN=target/uniffi-swift
rm -rf "$GEN" && mkdir -p "$GEN"
cargo run -q -p ba-ffi --bin uniffi-bindgen -- generate \
  --library target/aarch64-apple-darwin/release/libba_ffi.dylib --language swift --out-dir "$GEN"

HDR=target/uniffi-headers
rm -rf "$HDR" && mkdir -p "$HDR"
cp "$GEN"/ba_ffiFFI.h "$HDR"/
cp "$GEN"/ba_ffiFFI.modulemap "$HDR"/module.modulemap
cp "$GEN"/ba_ffi.swift "$PKG"/Sources/BaCore/ba_ffi.swift

rm -rf "$PKG"/BaFFI.xcframework
args=()
for t in "${TARGETS[@]}"; do
  args+=(-library "target/$t/release/libba_ffi.a" -headers "$HDR")
done
xcodebuild -create-xcframework "${args[@]}" -output "$PKG"/BaFFI.xcframework >/dev/null
echo "Built $PKG/BaFFI.xcframework ($(cat crates/ba-ffi/Cargo.toml >/dev/null; grep -m1 '^version' Cargo.toml | cut -d'"' -f2))"
