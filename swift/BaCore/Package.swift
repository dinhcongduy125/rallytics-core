// swift-tools-version: 6.0
// Swift wrapper around the Rust core (ba-ffi). Build the binary first: `make ios-core`.
import PackageDescription

let package = Package(
    name: "BaCore",
    platforms: [.iOS(.v18), .macOS(.v14)],
    products: [.library(name: "BaCore", targets: ["BaCore"])],
    targets: [
        .binaryTarget(name: "BaFFI", path: "BaFFI.xcframework"),
        .target(
            name: "BaCore",
            dependencies: ["BaFFI"],
            // UniFFI-generated code predates strict concurrency checking.
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(name: "BaCoreTests", dependencies: ["BaCore"]),
    ]
)
