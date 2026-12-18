#!/usr/bin/env bash
# Build ba-ffi for Android (arm64-v8a, x86_64), generate Kotlin bindings, run the Kotlin
# smoke test on the host JVM, and package core/android/build/ba-core.aar.
# The consuming app must also depend on JNA for Android: "net.java.dev.jna:jna:5.17.0@aar".
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
export JAVA_HOME="${JAVA_HOME:-$(/usr/libexec/java_home -v 17)}"
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$(ls -d "$SDK"/ndk/* 2>/dev/null | sort -V | tail -1)}"
[ -d "$ANDROID_NDK_HOME" ] || { echo "Android NDK not found (install via sdkmanager 'ndk;<version>')" >&2; exit 1; }
KC="${KOTLINC_HOME:-/Applications/Android Studio.app/Contents/plugins/Kotlin/kotlinc}"
JNA_VER=5.17.0
JNA=target/jvm-deps/jna-$JNA_VER.jar
OUT=android/build
rm -rf "$OUT" && mkdir -p "$OUT"/aar/jni "$OUT"/kotlin

# 1. Native libraries.
cargo ndk -t arm64-v8a -t x86_64 --platform 26 -o "$OUT"/aar/jni build -p ba-ffi --release --lib

# 2. Kotlin bindings (from the host build, same scaffolding).
cargo build -q -p ba-ffi --release --lib
cargo run -q -p ba-ffi --bin uniffi-bindgen -- generate --no-format \
  --library target/release/libba_ffi.dylib --language kotlin --out-dir "$OUT"/kotlin

# 3. Host JVM smoke test: Kotlin calls project() and gets the Rust result.
if [ ! -f "$JNA" ]; then
  mkdir -p target/jvm-deps
  url=https://repo1.maven.org/maven2/net/java/dev/jna/jna/$JNA_VER/jna-$JNA_VER.jar
  curl -fsSL "$url" -o "$JNA"
  echo "$(curl -fsSL "$url.sha1")  $JNA" | shasum -a 1 -c - >/dev/null
fi
"$KC/bin/kotlinc" "$OUT"/kotlin/uniffi/ba_ffi/ba_ffi.kt android/test/ProjectTest.kt -cp "$JNA" -d "$OUT"/test.jar 2>/dev/null
"$JAVA_HOME/bin/java" -Djna.library.path=target/release -cp "$OUT/test.jar:$JNA:$KC/lib/kotlin-stdlib.jar" ProjectTestKt

# 4. AAR: classes.jar (bindings only) + jni/<abi>/libba_ffi.so + manifest.
"$KC/bin/kotlinc" "$OUT"/kotlin/uniffi/ba_ffi/ba_ffi.kt -cp "$JNA" -d "$OUT"/aar/classes.jar 2>/dev/null
cat > "$OUT"/aar/AndroidManifest.xml <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="uniffi.ba_ffi">
    <uses-sdk android:minSdkVersion="26" />
</manifest>
XML
(cd "$OUT"/aar && zip -qr ../ba-core.aar AndroidManifest.xml classes.jar jni)
echo "Built $OUT/ba-core.aar:"
unzip -l "$OUT"/ba-core.aar | awk 'NR>3 && $4 != "" {print "  " $4}' | grep -v -- "^  -"
