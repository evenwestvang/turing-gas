// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BFF",
    platforms: [.macOS(.v14)],
    targets: [
        .target(
            name: "BFF",
            path: "Sources/BFF",
            resources: [.process("Shaders")]
        ),
        .executableTarget(
            name: "BFFExecutable",
            dependencies: ["BFF"],
            path: "Sources/BFFExecutable"
        ),
        .testTarget(
            name: "BFFTests",
            dependencies: ["BFF"],
            path: "Tests/BFFTests"
        )
    ]
)
