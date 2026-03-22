// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BFF",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "BFF",
            path: "Sources",
            resources: [.process("Shaders")]
        )
    ]
)
