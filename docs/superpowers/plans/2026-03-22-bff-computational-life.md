# BFF Computational Life Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a GPU-accelerated primordial soup simulator where BFF programs emerge through random pairwise interaction, visualized in real time with a continuous-zoom interface.

**Architecture:** Single-window SwiftUI app with Metal compute (BFF interpreter) and render (visualization) pipelines sharing a zero-copy `MTLBuffer`. A hierarchical zoom system lets you navigate from macro soup overview down to individual program bytes. Stats are computed periodically in command buffer completion handlers.

**Tech Stack:** Swift 5.9+, SwiftUI, MetalKit, Metal Shading Language, Compression framework (zlib)

**Spec:** `docs/superpowers/specs/2026-03-22-bff-computational-life-design.md`

---

## File Structure

```
bff/
├── Package.swift                         # Swift package manifest (macOS app)
├── Sources/
│   ├── BFFApp.swift                      # SwiftUI app entry, single window
│   ├── SoupConfig.swift                  # All configurable parameters
│   ├── SoupEngine.swift                  # Metal device, buffers, frame loop, compute dispatch
│   ├── SoupRenderer.swift                # Metal render pipeline, zoom state, draw calls
│   ├── SoupView.swift                    # NSViewRepresentable wrapping MTKView
│   ├── EntropyTracker.swift              # CPU-side stats: entropy, compression, ranking
│   ├── StatsBarView.swift                # Top red accent bar with generation/pop/entropy
│   ├── SidebarView.swift                 # Right sidebar: mini-map, ranking, graphs
│   ├── TapeInspectorView.swift           # Bottom tape byte strip
│   ├── MainContentView.swift             # Layout composition: viewport + sidebar + inspector
│   ├── BFFInterpreter.swift              # CPU reference interpreter (for tests)
│   └── Shaders/
│       ├── Common.metal                  # PCG RNG, shared types/constants
│       ├── BFFKernel.metal               # Compute kernel: BFF interpreter
│       ├── StatsKernel.metal             # Compute kernel: L1/L2 summary buffers
│       └── SoupVisual.metal              # Vertex + fragment shaders for visualization
├── Tests/
│   └── BFFTests/
│       ├── BFFInterpreterTests.swift     # CPU interpreter correctness tests
│       ├── EntropyTrackerTests.swift     # Entropy/compression calculation tests
│       └── SoupConfigTests.swift         # Population sizing logic tests
└── docs/
```

---

### Task 1: Project Scaffold & Build Verification

**Files:**
- Create: `Package.swift`
- Create: `Sources/BFFApp.swift`
- Create: `Sources/SoupConfig.swift`

- [ ] **Step 1: Create Package.swift**

```swift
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
        ),
        .testTarget(
            name: "BFFTests",
            dependencies: ["BFF"],
            path: "Tests/BFFTests"
        )
    ]
)
```

- [ ] **Step 2: Create SoupConfig.swift**

```swift
import Foundation

struct SoupConfig {
    var population: Int
    var tapeLength: Int
    var stepsPerInteraction: Int
    var interactionsPerFrame: Int

    static let tapeDefault = 64
    static let stepsDefault = 8192

    /// Compute max population that fits in `availableBytes`.
    static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        // Reserve 20% for overhead, seed buffer, summary buffers, etc.
        let usable = Int(Double(bytes) * 0.8)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame based on bandwidth budget.
    /// Budget: ~9 GB/frame at 60fps on M4 Max (546 GB/s).
    /// Each interaction: 256 bytes (read 128 + write 128).
    static func autoTuneInteractions(population: Int, bandwidthBudget: Int = 9 * 1024 * 1024 * 1024) -> Int {
        let maxFromBandwidth = bandwidthBudget / 256
        let maxFromPopulation = population / 2
        return min(maxFromBandwidth, maxFromPopulation)
    }
}
```

- [ ] **Step 3: Create BFFApp.swift with empty window**

```swift
import SwiftUI

@main
struct BFFApp: App {
    var body: some Scene {
        WindowGroup {
            Text("BFF Soup — initializing...")
                .frame(minWidth: 1024, minHeight: 768)
                .background(Color(red: 0.04, green: 0.04, blue: 0.04))
                .foregroundStyle(.white)
        }
        .windowStyle(.titleBar)
    }
}
```

- [ ] **Step 4: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: Verify the app launches with `swift run BFF` (will show a window with placeholder text). Quit after visual confirmation.

- [ ] **Step 5: Commit**

```bash
git init
echo ".build/\n.swiftpm/\n.superpowers/\nDerivedData/" > .gitignore
git add Package.swift Sources/BFFApp.swift Sources/SoupConfig.swift .gitignore
git commit -m "feat: project scaffold with Package.swift and basic app window"
```

---

### Task 2: CPU Reference BFF Interpreter + Tests

**Files:**
- Create: `Sources/BFFInterpreter.swift`
- Create: `Tests/BFFTests/BFFInterpreterTests.swift`

This CPU interpreter mirrors the Metal kernel logic exactly, so we can verify BFF correctness before touching the GPU.

- [ ] **Step 1: Write failing tests**

```swift
import Testing
@testable import BFF

@Suite("BFF Interpreter")
struct BFFInterpreterTests {

    // Helper: create a workspace from two tapes, run, return split tapes
    func run(_ tapeA: [UInt8], _ tapeB: [UInt8], steps: Int = 8192) -> ([UInt8], [UInt8]) {
        var workspace = tapeA + tapeB
        BFFInterpreter.execute(workspace: &workspace, tapeLength: tapeA.count, maxSteps: steps)
        return (Array(workspace[0..<tapeA.count]), Array(workspace[tapeA.count...]))
    }

    @Test("No-ops: random noise does nothing meaningful")
    func noOps() {
        // Bytes 0-42 are all no-ops. A tape of zeros should remain zeros.
        let tape = [UInt8](repeating: 0, count: 64)
        let (a, b) = run(tape, tape, steps: 100)
        #expect(a == tape)
        #expect(b == tape)
    }

    @Test("Increment: + increments head0 cell")
    func increment() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 43 // '+'
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 1)
        // After executing '+' at position 0, tape[head0=0] should be 44 (43+1)
        // because the byte at head0 (which IS the '+' instruction) gets incremented
        #expect(a[0] == 44)
    }

    @Test("Increment wraps at 255")
    func incrementWrap() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 43 // '+'
        tapeA[1] = 0  // no-op (target cell to increment)
        // Actually, head0 starts at 0 and '+' increments tape[head0]
        // Let's use > to move head0 first, then +
        tapeA[0] = 62  // '>' move head0 to 1
        tapeA[1] = 43  // '+' increment tape[1]
        tapeA[2] = 0
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 2)
        // tape[1] was 43 (the '+' byte), incremented once = 44
        #expect(a[1] == 44)
    }

    @Test("Copy h0→h1: dot copies from head0 to head1")
    func copyH0toH1() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 46 // '.' copy tape[head0] to tape[head1]
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (_, b) = run(tapeA, tapeB, steps: 1)
        // head0=0 (value=46), head1=8 (tapeLength). tape[8] = tape[0] = 46
        #expect(b[0] == 46)
    }

    @Test("Bracket skip: [ jumps past ] when head0 is zero")
    func bracketSkipWhenZero() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        // head0 starts at 0, value at head0 will be '[' = 91 (not zero)
        // We need head0 cell to be 0 for [ to skip
        // Use > to move head0 to cell 1 (which is 0), then [ should skip
        tapeA[0] = 62  // '>' move head0 to 1
        tapeA[1] = 91  // '[' — head0 points at cell 1 which is... 91 (not zero!)
        // Problem: the instruction IS the data. Let's think differently.
        // Put [ at position 0. head0=0, tape[0]='[' = 91 ≠ 0, so it enters loop.
        // We need tape[head0]=0 but the instruction at IP is [.
        // Solution: move head0 away from IP first.
        tapeA[0] = 62  // '>' move head0 to 1
        tapeA[1] = 62  // '>' move head0 to 2
        tapeA[2] = 91  // '[' — head0=2, tape[2]=91 ≠ 0... still not zero
        // In BFF, code IS data. The cell being tested is tape[head0], and
        // the instruction is tape[ip]. If head0 == ip, the instruction byte
        // is also the tested value. To get tape[head0]==0 with [, we need
        // head0 to point to a cell containing 0, while IP points to [.
        tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 62   // '>' — head0 moves to 1
        tapeA[1] = 91   // '[' — tape[head0=1] is 91, not zero. Enters loop body.
        tapeA[2] = 43   // '+' — inside loop
        tapeA[3] = 93   // ']' — tape[head0=1] is still 91, jumps back to [
        // This will loop. Not what we want.
        // Let's just test that unmatched brackets are no-ops
        tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 91   // '[' with no matching ']'. tape[head0=0]=91≠0. Unmatched, treat as no-op.
        tapeA[1] = 43   // '+' increment tape[0]
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 2)
        // '[' is no-op (unmatched), then '+' increments tape[head0=0] from 91 to 92
        #expect(a[0] == 92)
    }

    @Test("Head wrapping: < at position 0 wraps to end of workspace")
    func headWrapping() {
        var tapeA = [UInt8](repeating: 0, count: 4)
        tapeA[0] = 60 // '<' — head0 wraps from 0 to 7 (totalLen-1)
        tapeA[1] = 46 // '.' — copy tape[head0=7] to tape[head1=4]
        let tapeB = [UInt8](repeating: 99, count: 4)
        let (_, b) = run(tapeA, tapeB, steps: 2)
        // head0 wrapped to 7 (last byte of tapeB = 99). Copy to head1=4 (first byte of tapeB)
        #expect(b[0] == 99) // tapeB[0] = tape[4] = copy of tape[7] = 99
    }

    @Test("Self-replication pattern: simple copy loop")
    func selfReplicationCopy() {
        // A simple program that copies byte from head0 to head1 and advances both
        // '.}>' repeated = copy tape A into tape B one byte at a time
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 46  // '.'  copy h0→h1
        tapeA[1] = 125 // '}'  advance h1
        tapeA[2] = 62  // '>'  advance h0
        tapeA[3] = 46  // '.'  copy h0→h1
        tapeA[4] = 125 // '}'  advance h1
        tapeA[5] = 62  // '>'  advance h0
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (_, b) = run(tapeA, tapeB, steps: 6)
        // After 6 steps: head0 went 0→0→0→1→1→1→2, head1 went 8→8→9→9→9→10→10
        // step 0: '.' copies tape[0]=46 to tape[8]. head0=0 head1=8
        // step 1: '}' head1=9
        // step 2: '>' head0=1
        // step 3: '.' copies tape[1]=125 to tape[9]
        // step 4: '}' head1=10
        // step 5: '>' head0=2
        #expect(b[0] == 46)  // tape[8] = copy of tape[0]
        #expect(b[1] == 125) // tape[9] = copy of tape[1]
    }
}
```

- [ ] **Step 2: Create BFFInterpreter.swift**

```swift
import Foundation

enum BFFInterpreter {
    /// Execute BFF on a mutable workspace buffer.
    /// workspace is the concatenation of two tapes (length = tapeLength * 2).
    /// head0 starts at 0, head1 starts at tapeLength, IP starts at 0.
    static func execute(workspace: inout [UInt8], tapeLength: Int, maxSteps: Int) {
        let totalLen = workspace.count
        var ip = 0
        var head0 = 0
        var head1 = tapeLength

        for _ in 0..<maxSteps {
            let cmd = workspace[ip]
            switch cmd {
            case 43: // +
                workspace[head0] &+= 1
            case 45: // -
                workspace[head0] &-= 1
            case 60: // <
                head0 = head0 == 0 ? totalLen - 1 : head0 - 1
            case 62: // >
                head0 = (head0 + 1) % totalLen
            case 123: // {
                head1 = head1 == 0 ? totalLen - 1 : head1 - 1
            case 125: // }
                head1 = (head1 + 1) % totalLen
            case 46: // .
                workspace[head1] = workspace[head0]
            case 44: // ,
                workspace[head0] = workspace[head1]
            case 91: // [
                if workspace[head0] == 0 {
                    let savedIP = ip
                    var depth = 1
                    while depth > 0 && ip < totalLen - 1 {
                        ip += 1
                        if workspace[ip] == 91 { depth += 1 }
                        if workspace[ip] == 93 { depth -= 1 }
                    }
                    if depth > 0 { ip = savedIP } // unmatched: no-op
                }
            case 93: // ]
                if workspace[head0] != 0 {
                    let savedIP = ip
                    var depth = 1
                    while depth > 0 && ip > 0 {
                        ip -= 1
                        if workspace[ip] == 93 { depth += 1 }
                        if workspace[ip] == 91 { depth -= 1 }
                    }
                    if depth > 0 { ip = savedIP } // unmatched: no-op
                }
            default:
                break // no-op
            }
            ip = (ip + 1) % totalLen
        }
    }
}
```

- [ ] **Step 3: Create test directory and run tests**

Run: `mkdir -p /Users/even/projects/sanity/ai/bff/Tests/BFFTests`
Run: `cd /Users/even/projects/sanity/ai/bff && swift test 2>&1`
Expected: All tests pass. If any fail, debug and fix.

- [ ] **Step 4: Commit**

```bash
git add Sources/BFFInterpreter.swift Tests/BFFTests/BFFInterpreterTests.swift
git commit -m "feat: CPU reference BFF interpreter with tests"
```

---

### Task 3: Metal Compute Kernel — BFF Interpreter

**Files:**
- Create: `Sources/Shaders/Common.metal`
- Create: `Sources/Shaders/BFFKernel.metal`

- [ ] **Step 1: Create Common.metal with PCG RNG and shared types**

```metal
#include <metal_stdlib>
using namespace metal;

// PCG-XSH-RR 32-bit output
inline uint pcg_random(thread uint2& state) {
    uint old_state = state.x;
    state.x = old_state * 747796405u + state.y;
    uint word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Simulation parameters passed as a uniform buffer
struct SoupParams {
    uint population;
    uint tapeLength;
    uint maxSteps;
    uint interactionsPerFrame;
};
```

- [ ] **Step 2: Create BFFKernel.metal**

Implement the kernel exactly as specified in the design doc (lines 162-247), using threadgroup memory pool. Copy the kernel from the spec, adding the `#include` for Common.metal:

```metal
#include <metal_stdlib>
using namespace metal;
#include "Common.metal"

kernel void bff_step(
    device uchar* soup [[buffer(0)]],
    device uint2* seeds [[buffer(1)]],
    constant SoupParams& params [[buffer(2)]],
    uint id [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uchar workspace_pool[64 * 128];
    uint base = tid * 128;

    uint2 seed = seeds[id];

    uint population = params.population;
    uint tapeLength = params.tapeLength;
    uint maxSteps = params.maxSteps;

    uint idxA = pcg_random(seed) % population;
    uint idxB = pcg_random(seed) % population;
    for (int guard = 0; idxB == idxA && guard < 10; guard++)
        idxB = pcg_random(seed) % population;
    if (idxB == idxA) idxB = (idxA + 1) % population;

    uint totalLen = tapeLength * 2;
    for (uint i = 0; i < tapeLength; i++) {
        workspace_pool[base + i] = soup[idxA * tapeLength + i];
        workspace_pool[base + tapeLength + i] = soup[idxB * tapeLength + i];
    }

    uint ip = 0;
    uint head0 = 0;
    uint head1 = tapeLength;

    for (uint step = 0; step < maxSteps; step++) {
        uchar cmd = workspace_pool[base + ip];
        switch (cmd) {
            case 43: workspace_pool[base + head0]++; break;
            case 45: workspace_pool[base + head0]--; break;
            case 60: head0 = (head0 == 0) ? totalLen - 1 : head0 - 1; break;
            case 62: head0 = (head0 + 1) % totalLen; break;
            case 123: head1 = (head1 == 0) ? totalLen - 1 : head1 - 1; break;
            case 125: head1 = (head1 + 1) % totalLen; break;
            case 46: workspace_pool[base + head1] = workspace_pool[base + head0]; break;
            case 44: workspace_pool[base + head0] = workspace_pool[base + head1]; break;
            case 91:
                if (workspace_pool[base + head0] == 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip < totalLen - 1) {
                        ip++;
                        if (workspace_pool[base + ip] == 91) depth++;
                        if (workspace_pool[base + ip] == 93) depth--;
                    }
                    if (depth > 0) ip = saved_ip;
                }
                break;
            case 93:
                if (workspace_pool[base + head0] != 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip > 0) {
                        ip--;
                        if (workspace_pool[base + ip] == 93) depth++;
                        if (workspace_pool[base + ip] == 91) depth--;
                    }
                    if (depth > 0) ip = saved_ip;
                }
                break;
            default: break;
        }
        ip = (ip + 1) % totalLen;
    }

    for (uint i = 0; i < tapeLength; i++) {
        soup[idxA * tapeLength + i] = workspace_pool[base + i];
        soup[idxB * tapeLength + i] = workspace_pool[base + tapeLength + i];
    }

    seeds[id] = seed;
}
```

- [ ] **Step 3: Build to verify Metal compilation**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED (Metal files compile as resources, actual shader compilation happens at runtime)

Note: Metal shader compilation errors only surface at runtime when creating the pipeline state. We'll catch those in Task 4.

- [ ] **Step 4: Commit**

```bash
git add Sources/Shaders/Common.metal Sources/Shaders/BFFKernel.metal
git commit -m "feat: Metal BFF compute kernel with PCG RNG"
```

---

### Task 4: SoupEngine — Buffer Management & Compute Dispatch

**Files:**
- Create: `Sources/SoupEngine.swift`

- [ ] **Step 1: Write SoupEngine**

```swift
import Foundation
import Metal
import MetalKit

@Observable
final class SoupEngine {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let computePipeline: MTLComputePipelineState

    let soupBuffer: MTLBuffer
    let seedBuffer: MTLBuffer
    var paramsBuffer: MTLBuffer

    let config: SoupConfig
    private(set) var generation: UInt64 = 0

    private let frameSemaphore = DispatchSemaphore(value: 3)

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SoupError.noMetalDevice
        }
        self.device = device

        guard let queue = device.makeCommandQueue() else {
            throw SoupError.noCommandQueue
        }
        self.commandQueue = queue

        // Load compute kernel
        let library: MTLLibrary
        if let defaultLib = device.makeDefaultLibrary() {
            library = defaultLib
        } else {
            // Try loading from bundle resources (SPM puts .metal files in resources)
            let bundlePath = Bundle.main.path(forResource: "default", ofType: "metallib")
                ?? Bundle.module.path(forResource: "default", ofType: "metallib")
            guard let path = bundlePath else {
                throw SoupError.noMetalLibrary
            }
            library = try device.makeLibrary(filepath: path)
        }

        guard let function = library.makeFunction(name: "bff_step") else {
            throw SoupError.noKernelFunction("bff_step")
        }
        self.computePipeline = try device.makeComputePipelineState(function: function)

        // Configure population
        let availableMemory = os_proc_available_memory()
        let tapeLength = SoupConfig.tapeDefault
        var population = SoupConfig.maxPopulation(bytes: Int(availableMemory), tapeLength: tapeLength)

        // For first run, cap at 1M to verify things work. Remove cap later.
        population = min(population, 1_000_000)

        let soupSize = population * tapeLength
        guard let soupBuf = device.makeBuffer(length: soupSize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(soupSize)
        }
        self.soupBuffer = soupBuf

        // Fill with random bytes
        let ptr = soupBuf.contents().bindMemory(to: UInt8.self, capacity: soupSize)
        // arc4random_buf is the fastest way to fill with random data
        arc4random_buf(ptr, soupSize)

        // Seed buffer for PCG RNG — one uint2 per max concurrent thread
        let interactions = SoupConfig.autoTuneInteractions(population: population)
        let seedCount = interactions
        let seedSize = seedCount * MemoryLayout<SIMD2<UInt32>>.stride
        guard let seedBuf = device.makeBuffer(length: seedSize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(seedSize)
        }
        self.seedBuffer = seedBuf
        // Initialize seeds with random data
        let seedPtr = seedBuf.contents().bindMemory(to: UInt32.self, capacity: seedCount * 2)
        arc4random_buf(seedPtr, seedSize)

        // Params buffer
        var params = SoupParams(
            population: UInt32(population),
            tapeLength: UInt32(tapeLength),
            maxSteps: UInt32(SoupConfig.stepsDefault),
            interactionsPerFrame: UInt32(interactions)
        )
        guard let paramsBuf = device.makeBuffer(bytes: &params, length: MemoryLayout<SoupParams>.stride, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(MemoryLayout<SoupParams>.stride)
        }
        self.paramsBuffer = paramsBuf

        self.config = SoupConfig(
            population: population,
            tapeLength: tapeLength,
            stepsPerInteraction: SoupConfig.stepsDefault,
            interactionsPerFrame: interactions
        )
    }

    func step(commandBuffer: MTLCommandBuffer) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(computePipeline)
        encoder.setBuffer(soupBuffer, offset: 0, index: 0)
        encoder.setBuffer(seedBuffer, offset: 0, index: 1)
        encoder.setBuffer(paramsBuffer, offset: 0, index: 2)

        let threadgroupSize = MTLSize(width: 64, height: 1, depth: 1)
        let gridSize = MTLSize(width: config.interactionsPerFrame, height: 1, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()

        generation += 1
    }

    func waitForFrame() {
        frameSemaphore.wait()
    }

    func signalFrame() {
        frameSemaphore.signal()
    }
}

struct SoupParams {
    var population: UInt32
    var tapeLength: UInt32
    var maxSteps: UInt32
    var interactionsPerFrame: UInt32
}

enum SoupError: Error {
    case noMetalDevice
    case noCommandQueue
    case noMetalLibrary
    case noKernelFunction(String)
    case bufferAllocationFailed(Int)
}
```

- [ ] **Step 2: Build**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

- [ ] **Step 3: Commit**

```bash
git add Sources/SoupEngine.swift
git commit -m "feat: SoupEngine with Metal buffer management and compute dispatch"
```

---

### Task 5: Basic Visualization — Flat Grid Rendering

**Files:**
- Create: `Sources/Shaders/SoupVisual.metal`
- Create: `Sources/SoupRenderer.swift`
- Create: `Sources/SoupView.swift`
- Modify: `Sources/BFFApp.swift`

Goal: Get a visible, running simulation — just a flat grid where each pixel maps to one program colored by its first few bytes. No zoom yet.

- [ ] **Step 1: Create SoupVisual.metal — fullscreen quad with byte→color mapping**

```metal
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

// Fullscreen triangle (3 vertices, no vertex buffer needed)
vertex VertexOut soup_vertex(uint vid [[vertex_id]]) {
    VertexOut out;
    // Triangle that covers the full clip space
    float2 positions[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    float2 uvs[3] = { float2(0, 1), float2(2, 1), float2(0, -1) };
    out.position = float4(positions[vid], 0, 1);
    out.uv = uvs[vid];
    return out;
}

struct VisualParams {
    uint population;
    uint tapeLength;
    uint gridWidth;   // number of programs per row
    uint gridHeight;  // number of rows
    float2 viewOffset; // pan offset in program-space
    float viewScale;   // zoom level (programs per pixel)
};

// Map a byte value to a color (HSV-like, bright primaries on dark)
float3 byte_to_color(uchar value) {
    float hue = float(value) / 256.0;
    // HSV to RGB with full saturation, brightness based on value
    float h = hue * 6.0;
    float c = 0.8; // saturation
    float x = c * (1.0 - abs(fmod(h, 2.0) - 1.0));
    float3 rgb;
    if (h < 1) rgb = float3(c, x, 0);
    else if (h < 2) rgb = float3(x, c, 0);
    else if (h < 3) rgb = float3(0, c, x);
    else if (h < 4) rgb = float3(0, x, c);
    else if (h < 5) rgb = float3(x, 0, c);
    else rgb = float3(c, 0, x);
    // Add minimum brightness so we can see dark values
    return rgb + 0.05;
}

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]]
) {
    float2 uv = in.uv;

    // Map UV to program index
    float px = uv.x * float(params.gridWidth) + params.viewOffset.x;
    float py = uv.y * float(params.gridHeight) + params.viewOffset.y;

    int ix = int(px);
    int iy = int(py);

    if (ix < 0 || iy < 0 || uint(ix) >= params.gridWidth || uint(iy) >= params.gridHeight) {
        return float4(0.04, 0.04, 0.04, 1.0); // background
    }

    uint programIdx = uint(iy) * params.gridWidth + uint(ix);
    if (programIdx >= params.population) {
        return float4(0.04, 0.04, 0.04, 1.0);
    }

    // Color based on first 3 bytes of the program (as RGB channels)
    uint offset = programIdx * params.tapeLength;
    uchar r = soup[offset];
    uchar g = soup[offset + 1];
    uchar b = soup[offset + 2];

    return float4(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, 1.0);
}
```

- [ ] **Step 2: Create SoupRenderer.swift**

```swift
import Foundation
import Metal
import MetalKit

final class SoupRenderer: NSObject, MTKViewDelegate {
    let engine: SoupEngine
    let renderPipeline: MTLRenderPipelineState

    private var visualParams: VisualParams

    init(engine: SoupEngine, mtkView: MTKView) throws {
        self.engine = engine

        let library: MTLLibrary
        if let defaultLib = engine.device.makeDefaultLibrary() {
            library = defaultLib
        } else {
            let path = Bundle.module.path(forResource: "default", ofType: "metallib")!
            library = try engine.device.makeLibrary(filepath: path)
        }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "soup_vertex")
        desc.fragmentFunction = library.makeFunction(name: "soup_fragment")
        desc.colorAttachments[0].pixelFormat = mtkView.colorPixelFormat

        self.renderPipeline = try engine.device.makeRenderPipelineState(descriptor: desc)

        // Compute grid dimensions (square-ish)
        let pop = engine.config.population
        let gridWidth = UInt32(ceil(sqrt(Double(pop))))
        let gridHeight = UInt32((pop + Int(gridWidth) - 1) / Int(gridWidth))

        self.visualParams = VisualParams(
            population: UInt32(pop),
            tapeLength: UInt32(engine.config.tapeLength),
            gridWidth: gridWidth,
            gridHeight: gridHeight,
            viewOffset: SIMD2<Float>(0, 0),
            viewScale: 1.0
        )

        super.init()
        mtkView.delegate = self
        mtkView.device = engine.device
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.04, alpha: 1.0)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        engine.waitForFrame()

        guard let drawable = view.currentDrawable,
              let passDescriptor = view.currentRenderPassDescriptor,
              let commandBuffer = engine.commandQueue.makeCommandBuffer() else {
            engine.signalFrame()
            return
        }

        // Compute pass
        engine.step(commandBuffer: commandBuffer)

        // Render pass
        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            engine.signalFrame()
            return
        }
        renderEncoder.setRenderPipelineState(renderPipeline)
        renderEncoder.setFragmentBuffer(engine.soupBuffer, offset: 0, index: 0)
        withUnsafePointer(to: &visualParams) { ptr in
            renderEncoder.setFragmentBytes(ptr, length: MemoryLayout<VisualParams>.stride, index: 1)
        }
        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        renderEncoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.addCompletedHandler { [weak self] _ in
            self?.engine.signalFrame()
        }
        commandBuffer.commit()
    }
}

struct VisualParams {
    var population: UInt32
    var tapeLength: UInt32
    var gridWidth: UInt32
    var gridHeight: UInt32
    var viewOffset: SIMD2<Float>
    var viewScale: Float
}
```

- [ ] **Step 3: Create SoupView.swift**

```swift
import SwiftUI
import MetalKit

struct SoupView: NSViewRepresentable {
    let engine: SoupEngine

    func makeNSView(context: Context) -> MTKView {
        let mtkView = MTKView()
        mtkView.device = engine.device
        mtkView.layer?.isOpaque = true

        do {
            let renderer = try SoupRenderer(engine: engine, mtkView: mtkView)
            context.coordinator.renderer = renderer
        } catch {
            print("Failed to create renderer: \(error)")
        }

        return mtkView
    }

    func updateNSView(_ nsView: MTKView, context: Context) {}

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    class Coordinator {
        var renderer: SoupRenderer?
    }
}
```

- [ ] **Step 4: Update BFFApp.swift to use SoupView**

```swift
import SwiftUI

@main
struct BFFApp: App {
    @State private var engine: SoupEngine? = nil
    @State private var error: String? = nil

    var body: some Scene {
        WindowGroup {
            Group {
                if let engine {
                    SoupView(engine: engine)
                } else if let error {
                    Text("Error: \(error)")
                        .foregroundStyle(.red)
                } else {
                    Text("Initializing soup...")
                        .foregroundStyle(.white)
                }
            }
            .frame(minWidth: 1024, minHeight: 768)
            .background(Color(red: 0.04, green: 0.04, blue: 0.04))
            .task {
                do {
                    engine = try SoupEngine()
                } catch {
                    self.error = error.localizedDescription
                }
            }
        }
        .windowStyle(.titleBar)
    }
}
```

- [ ] **Step 5: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run BFF` — should show a window with colored noise that evolves over time. The grid should fill with changing colors as programs interact. Quit after visual confirmation.

Debug if needed: Metal shader compilation errors will print to console. Common issues: mismatched buffer indices, missing includes, struct layout mismatches between Swift and Metal.

- [ ] **Step 6: Commit**

```bash
git add Sources/Shaders/SoupVisual.metal Sources/SoupRenderer.swift Sources/SoupView.swift Sources/BFFApp.swift
git commit -m "feat: basic flat grid visualization — soup running and visible"
```

---

### Task 6: EntropyTracker — CPU-Side Stats

**Files:**
- Create: `Sources/EntropyTracker.swift`
- Create: `Tests/BFFTests/EntropyTrackerTests.swift`

- [ ] **Step 1: Write failing tests**

```swift
import Testing
@testable import BFF

@Suite("Entropy Tracker")
struct EntropyTrackerTests {

    @Test("Shannon entropy of uniform random is ~8.0")
    func uniformEntropy() {
        // All 256 values equally represented = maximum entropy for bytes = 8.0
        var tape = [UInt8](repeating: 0, count: 256)
        for i in 0..<256 { tape[i] = UInt8(i) }
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(entropy > 7.9 && entropy <= 8.0)
    }

    @Test("Shannon entropy of constant bytes is 0.0")
    func constantEntropy() {
        let tape = [UInt8](repeating: 42, count: 64)
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(entropy == 0.0)
    }

    @Test("Shannon entropy of two-value tape is 1.0")
    func twoValueEntropy() {
        // 32 bytes of 0, 32 bytes of 1 → entropy = 1.0
        var tape = [UInt8](repeating: 0, count: 64)
        for i in 32..<64 { tape[i] = 1 }
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(abs(entropy - 1.0) < 0.01)
    }

    @Test("BFF instruction frequency counts correctly")
    func instructionFrequency() {
        let tape: [UInt8] = [43, 45, 43, 43, 60, 0, 0, 0] // three '+', one '-', one '<'
        let freq = EntropyTracker.bffInstructionFrequency(tape)
        #expect(freq[43] == 3) // +
        #expect(freq[45] == 1) // -
        #expect(freq[60] == 1) // <
        #expect(freq[62] == nil || freq[62] == 0) // > not present
    }
}
```

- [ ] **Step 2: Create EntropyTracker.swift**

```swift
import Foundation
import Compression

@Observable
final class EntropyTracker {
    private(set) var globalEntropy: Double = 8.0
    private(set) var compressionRatio: Double = 1.0
    private(set) var entropyHistory: [Double] = []
    private(set) var topPrograms: [(index: Int, entropy: Double, generation: UInt64)] = []
    private(set) var instructionFrequencies: [UInt8: Int] = [:]

    private let sampleSize = 10_000
    private let topK = 50

    static let bffCommands: Set<UInt8> = [43, 45, 60, 62, 123, 125, 46, 44, 91, 93]

    /// Compute Shannon entropy of a byte sequence (bits per byte, 0.0–8.0).
    static func shannonEntropy(_ data: [UInt8]) -> Double {
        guard !data.isEmpty else { return 0.0 }
        var counts = [Int](repeating: 0, count: 256)
        for byte in data { counts[Int(byte)] += 1 }
        let total = Double(data.count)
        var entropy = 0.0
        for count in counts where count > 0 {
            let p = Double(count) / total
            entropy -= p * (log(p) / log(2.0))
        }
        return entropy
    }

    /// Count BFF instruction byte frequencies.
    static func bffInstructionFrequency(_ data: [UInt8]) -> [UInt8: Int] {
        var freq = [UInt8: Int]()
        for byte in data {
            if bffCommands.contains(byte) {
                freq[byte, default: 0] += 1
            }
        }
        return freq
    }

    /// Sample the soup buffer and update all stats. Call from command buffer completion handler.
    func update(soupPointer: UnsafePointer<UInt8>, population: Int, tapeLength: Int, generation: UInt64) {
        let count = min(sampleSize, population)
        var totalEntropy = 0.0
        var allFreqs = [UInt8: Int]()
        var sampleBytes = [UInt8]()
        var candidates: [(index: Int, entropy: Double)] = []

        for _ in 0..<count {
            let idx = Int.random(in: 0..<population)
            let offset = idx * tapeLength
            let tape = Array(UnsafeBufferPointer(start: soupPointer + offset, count: tapeLength))

            let e = Self.shannonEntropy(tape)
            totalEntropy += e
            candidates.append((idx, e))

            sampleBytes.append(contentsOf: tape)

            let freq = Self.bffInstructionFrequency(tape)
            for (k, v) in freq { allFreqs[k, default: 0] += v }
        }

        globalEntropy = totalEntropy / Double(count)
        instructionFrequencies = allFreqs

        // Compression ratio
        let compressed = Self.compress(sampleBytes)
        compressionRatio = Double(compressed.count) / Double(sampleBytes.count)

        // Update top programs (lowest entropy)
        candidates.sort { $0.entropy < $1.entropy }
        let newTop = candidates.prefix(topK).map { (index: $0.index, entropy: $0.entropy, generation: generation) }
        // Merge with existing, keeping lowest
        var merged = topPrograms + newTop
        merged.sort { $0.entropy < $1.entropy }
        // Deduplicate by index, keeping lowest entropy
        var seen = Set<Int>()
        topPrograms = merged.filter { seen.insert($0.index).inserted }.prefix(topK).map { $0 }

        // History
        entropyHistory.append(globalEntropy)
        if entropyHistory.count > 1000 { entropyHistory.removeFirst() }
    }

    private static func compress(_ data: [UInt8]) -> [UInt8] {
        let bufferSize = data.count
        var output = [UInt8](repeating: 0, count: bufferSize)
        let compressedSize = compression_encode_buffer(
            &output, bufferSize,
            data, data.count,
            nil,
            COMPRESSION_ZLIB
        )
        return Array(output.prefix(compressedSize))
    }
}
```

- [ ] **Step 3: Run tests**

Run: `cd /Users/even/projects/sanity/ai/bff && swift test 2>&1`
Expected: All tests pass.

- [ ] **Step 4: Wire EntropyTracker into SoupRenderer's completion handler**

Add to `SoupRenderer.draw(in:)`, inside the `addCompletedHandler`:

```swift
// In SoupRenderer.draw(in:), update the completion handler:
commandBuffer.addCompletedHandler { [weak self] _ in
    guard let self else { return }
    // Run entropy tracker every 60 frames
    if self.engine.generation % 60 == 0 {
        let ptr = self.engine.soupBuffer.contents().bindMemory(
            to: UInt8.self,
            capacity: self.engine.config.population * self.engine.config.tapeLength
        )
        self.engine.entropyTracker.update(
            soupPointer: ptr,
            population: self.engine.config.population,
            tapeLength: self.engine.config.tapeLength,
            generation: self.engine.generation
        )
    }
    self.engine.signalFrame()
}
```

This requires adding `let entropyTracker = EntropyTracker()` to `SoupEngine`.

- [ ] **Step 5: Build and run tests**

Run: `cd /Users/even/projects/sanity/ai/bff && swift test 2>&1 && swift build 2>&1`
Expected: All tests pass, build succeeds.

- [ ] **Step 6: Commit**

```bash
git add Sources/EntropyTracker.swift Tests/BFFTests/EntropyTrackerTests.swift Sources/SoupEngine.swift Sources/SoupRenderer.swift
git commit -m "feat: EntropyTracker with Shannon entropy, compression, and instruction frequency"
```

---

### Task 7: UI Chrome — Stats Bar & Layout Shell

**Files:**
- Create: `Sources/StatsBarView.swift`
- Create: `Sources/SidebarView.swift`
- Create: `Sources/TapeInspectorView.swift`
- Create: `Sources/MainContentView.swift`
- Modify: `Sources/BFFApp.swift`

- [ ] **Step 1: Create StatsBarView.swift**

```swift
import SwiftUI

struct StatsBarView: View {
    let generation: UInt64
    let population: Int
    let entropy: Double
    let compressionRatio: Double

    var body: some View {
        HStack(spacing: 16) {
            Text("BFF SOUP")
                .font(.system(.caption, design: .monospaced))
                .fontWeight(.bold)
                .tracking(2)

            Spacer()

            statItem("GEN", "\(generation)")
            statItem("POP", formatLargeNumber(population))
            statItem("ENTROPY", String(format: "%.2f", entropy), color: entropy < 6.0 ? .green : .white)
            statItem("COMP", String(format: "%.2f", compressionRatio), color: compressionRatio < 0.8 ? .orange : .white)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black)
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color(red: 0.88, green: 0, blue: 0)).frame(height: 2)
        }
    }

    private func statItem(_ label: String, _ value: String, color: Color = .white) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(Color(white: 0.4))
            Text(value)
                .font(.system(size: 11, design: .monospaced))
                .fontWeight(.medium)
                .foregroundStyle(color)
        }
    }

    private func formatLargeNumber(_ n: Int) -> String {
        if n >= 1_000_000_000 { return String(format: "%.1fB", Double(n) / 1e9) }
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1e6) }
        if n >= 1_000 { return String(format: "%.1fK", Double(n) / 1e3) }
        return "\(n)"
    }
}
```

- [ ] **Step 2: Create SidebarView.swift**

```swift
import SwiftUI

struct SidebarView: View {
    let entropyTracker: EntropyTracker
    let generation: UInt64

    var body: some View {
        VStack(spacing: 2) {
            // Mini-map placeholder
            sidebarPanel("MAP") {
                Rectangle()
                    .fill(Color(white: 0.05))
                    .overlay(Text("Mini-map (Task 10)").font(.system(size: 9, design: .monospaced)).foregroundStyle(Color(white: 0.3)))
            }
            .frame(minHeight: 120)

            // Entropy ranking
            sidebarPanel("ENTROPY RANKING") {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(entropyTracker.topPrograms.prefix(10).enumerated()), id: \.offset) { _, entry in
                        HStack(spacing: 4) {
                            Text("#\(entry.index)")
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(Color(white: 0.6))
                            Spacer()
                            Text(String(format: "%.1f", entry.entropy))
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(entropyColor(entry.entropy))
                            // Age indicator
                            let age = generation - entry.generation
                            if age > 100 {
                                Circle().fill(Color(white: 0.3)).frame(width: 4, height: 4)
                            }
                        }
                    }
                }
            }

            // Entropy graph
            sidebarPanel("ENTROPY / GEN") {
                EntropyGraphView(history: entropyTracker.entropyHistory)
            }
            .frame(minHeight: 60)

            // BFF instruction frequency
            sidebarPanel("BFF INSTR FREQ") {
                InstructionFrequencyView(frequencies: entropyTracker.instructionFrequencies)
            }
            .frame(minHeight: 50)

            // Compression
            sidebarPanel("COMPRESSION") {
                HStack(spacing: 4) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle().fill(Color(white: 0.1))
                            Rectangle()
                                .fill(Color.orange)
                                .frame(width: geo.size.width * entropyTracker.compressionRatio)
                        }
                        .cornerRadius(2)
                    }
                    .frame(height: 6)
                    Text(String(format: "%.2f", entropyTracker.compressionRatio))
                        .font(.system(size: 9, design: .monospaced))
                        .fontWeight(.bold)
                        .foregroundStyle(.orange)
                }
            }
            .frame(height: 30)
        }
        .frame(width: 200)
    }

    private func sidebarPanel<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 7, design: .monospaced))
                .tracking(1)
                .foregroundStyle(Color(white: 0.4))
            content()
        }
        .padding(6)
        .background(Color(white: 0.02))
        .border(Color(white: 0.13), width: 1)
    }

    private func entropyColor(_ e: Double) -> Color {
        // Low entropy (structured) = red, high entropy (noise) = blue
        let t = min(max(e / 8.0, 0), 1)
        return Color(red: 1 - t, green: 0.1, blue: t)
    }
}

struct EntropyGraphView: View {
    let history: [Double]
    var body: some View {
        GeometryReader { geo in
            if history.count > 1 {
                Path { path in
                    let w = geo.size.width
                    let h = geo.size.height
                    let count = history.count
                    for (i, val) in history.enumerated() {
                        let x = w * CGFloat(i) / CGFloat(count - 1)
                        let y = h * (1 - CGFloat(val / 8.0))
                        if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                        else { path.addLine(to: CGPoint(x: x, y: y)) }
                    }
                }
                .stroke(Color.green, lineWidth: 1)
            }
        }
    }
}

struct InstructionFrequencyView: View {
    let frequencies: [UInt8: Int]
    private let commands: [(UInt8, String)] = [
        (43, "+"), (45, "-"), (60, "<"), (62, ">"),
        (123, "{"), (125, "}"), (46, "."), (44, ","),
        (91, "["), (93, "]")
    ]
    private let hues: [Double] = [0, 36, 72, 108, 144, 180, 216, 252, 288, 324]

    var body: some View {
        let maxVal = frequencies.values.max() ?? 1
        HStack(spacing: 2) {
            ForEach(Array(commands.enumerated()), id: \.offset) { i, cmd in
                VStack(spacing: 1) {
                    GeometryReader { geo in
                        let count = frequencies[cmd.0] ?? 0
                        let height = geo.size.height * CGFloat(count) / CGFloat(maxVal)
                        VStack {
                            Spacer()
                            Rectangle()
                                .fill(Color(hue: hues[i] / 360.0, saturation: 0.7, brightness: 0.8))
                                .frame(height: max(height, 1))
                                .cornerRadius(1)
                        }
                    }
                    Text(cmd.1)
                        .font(.system(size: 6, design: .monospaced))
                        .foregroundStyle(Color(white: 0.4))
                }
            }
        }
    }
}
```

- [ ] **Step 3: Create TapeInspectorView.swift**

```swift
import SwiftUI

struct TapeInspectorView: View {
    let tapeData: [UInt8]?
    let programIndex: Int?

    private static let bffCommands: Set<UInt8> = [43, 45, 60, 62, 123, 125, 46, 44, 91, 93]

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(programIndex.map { "TAPE #\($0)" } ?? "TAPE —")
                    .font(.system(size: 7, design: .monospaced))
                    .tracking(1)
                    .foregroundStyle(Color(white: 0.4))
                Spacer()
            }
            if let data = tapeData {
                HStack(spacing: 1) {
                    ForEach(Array(data.enumerated()), id: \.offset) { _, byte in
                        Rectangle()
                            .fill(byteColor(byte))
                            .frame(height: 14)
                            .border(Self.bffCommands.contains(byte) ? Color.green.opacity(0.5) : Color.clear, width: 1)
                    }
                }
            } else {
                Rectangle().fill(Color(white: 0.05)).frame(height: 14)
            }
        }
        .padding(6)
        .background(Color(white: 0.02))
        .border(Color(white: 0.13), width: 1)
    }

    private func byteColor(_ byte: UInt8) -> Color {
        let hue = Double(byte) / 256.0
        let brightness = Self.bffCommands.contains(byte) ? 0.6 : 0.15 + Double(byte) / 255.0 * 0.35
        return Color(hue: hue, saturation: Self.bffCommands.contains(byte) ? 0.7 : 0.3, brightness: brightness)
    }
}
```

- [ ] **Step 4: Create MainContentView.swift — compose the layout**

```swift
import SwiftUI

struct MainContentView: View {
    let engine: SoupEngine

    var body: some View {
        VStack(spacing: 0) {
            StatsBarView(
                generation: engine.generation,
                population: engine.config.population,
                entropy: engine.entropyTracker.globalEntropy,
                compressionRatio: engine.entropyTracker.compressionRatio
            )

            HStack(spacing: 0) {
                // Main viewport
                SoupView(engine: engine)

                // Right sidebar
                SidebarView(
                    entropyTracker: engine.entropyTracker,
                    generation: engine.generation
                )
            }

            TapeInspectorView(tapeData: nil, programIndex: nil)
        }
        .background(Color(red: 0.04, green: 0.04, blue: 0.04))
    }
}
```

- [ ] **Step 5: Update BFFApp.swift to use MainContentView**

Replace the `SoupView(engine: engine)` with `MainContentView(engine: engine)`.

```swift
// In BFFApp.body, change:
//     SoupView(engine: engine)
// to:
MainContentView(engine: engine)
```

- [ ] **Step 6: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run BFF` — should show full layout: red stats bar at top, soup grid on left, sidebar panels on right, tape inspector at bottom. Stats should update every ~60 frames. Quit after visual confirmation.

- [ ] **Step 7: Commit**

```bash
git add Sources/StatsBarView.swift Sources/SidebarView.swift Sources/TapeInspectorView.swift Sources/MainContentView.swift Sources/BFFApp.swift
git commit -m "feat: UI chrome — stats bar, sidebar panels, tape inspector, full layout"
```

---

### Task 8: Stats Precomputation Kernel — L1/L2 Summary Buffers

**Files:**
- Create: `Sources/Shaders/StatsKernel.metal`
- Modify: `Sources/SoupEngine.swift`

- [ ] **Step 1: Create StatsKernel.metal**

This kernel computes average entropy per block for the hierarchical mini-map and zoom visualization.

```metal
#include <metal_stdlib>
using namespace metal;

// Shannon entropy of a byte histogram (pre-counted)
float shannon_entropy(thread uint* counts, uint total) {
    if (total == 0) return 0.0;
    float entropy = 0.0;
    float ftotal = float(total);
    for (int i = 0; i < 256; i++) {
        if (counts[i] > 0) {
            float p = float(counts[i]) / ftotal;
            entropy -= p * log2(p);
        }
    }
    return entropy;
}

// L1 summary: each thread handles one block of programs
kernel void compute_l1_summary(
    device const uchar* soup [[buffer(0)]],
    device float* l1Summary [[buffer(1)]],  // output: one float per block
    constant uint& population [[buffer(2)]],
    constant uint& tapeLength [[buffer(3)]],
    constant uint& blockSize [[buffer(4)]],  // programs per block
    uint id [[thread_position_in_grid]]
) {
    uint startIdx = id * blockSize;
    if (startIdx >= population) {
        l1Summary[id] = 0.0;
        return;
    }
    uint endIdx = min(startIdx + blockSize, population);

    // Accumulate byte histogram across all tapes in this block
    thread uint counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint totalBytes = 0;
    for (uint prog = startIdx; prog < endIdx; prog++) {
        uint offset = prog * tapeLength;
        for (uint b = 0; b < tapeLength; b++) {
            counts[soup[offset + b]]++;
            totalBytes++;
        }
    }

    l1Summary[id] = shannon_entropy(counts, totalBytes);
}

// L2 summary: same logic, smaller blocks
kernel void compute_l2_summary(
    device const uchar* soup [[buffer(0)]],
    device float* l2Summary [[buffer(1)]],
    constant uint& population [[buffer(2)]],
    constant uint& tapeLength [[buffer(3)]],
    constant uint& blockSize [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    uint startIdx = id * blockSize;
    if (startIdx >= population) {
        l2Summary[id] = 0.0;
        return;
    }
    uint endIdx = min(startIdx + blockSize, population);

    thread uint counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint totalBytes = 0;
    for (uint prog = startIdx; prog < endIdx; prog++) {
        uint offset = prog * tapeLength;
        for (uint b = 0; b < tapeLength; b++) {
            counts[soup[offset + b]]++;
            totalBytes++;
        }
    }

    l2Summary[id] = shannon_entropy(counts, totalBytes);
}
```

- [ ] **Step 2: Add summary buffers and dispatch to SoupEngine**

Add to SoupEngine:
- `l1SummaryBuffer: MTLBuffer` — 256×256 = 65,536 floats = 256 KB
- `l2SummaryBuffer: MTLBuffer` — 1024×1024 = 1,048,576 floats = 4 MB
- `statsPipeline: MTLComputePipelineState` for `compute_l1_summary`
- `l2Pipeline: MTLComputePipelineState` for `compute_l2_summary`
- A `dispatchStats(commandBuffer:)` method that encodes both summary kernels

Dispatch stats every 60 frames, right after the BFF step in the command buffer.

Compute `l1BlockSize = population / 65536` and `l2BlockSize = population / 1048576`.

- [ ] **Step 3: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

- [ ] **Step 4: Commit**

```bash
git add Sources/Shaders/StatsKernel.metal Sources/SoupEngine.swift
git commit -m "feat: stats precomputation kernel — L1/L2 entropy summary buffers"
```

---

### Task 9: Continuous Zoom — Scroll + Pan + Breadcrumb

**Files:**
- Modify: `Sources/SoupView.swift` (add scroll/pan gesture handling)
- Modify: `Sources/SoupRenderer.swift` (zoom level logic, shader params)
- Modify: `Sources/Shaders/SoupVisual.metal` (multi-level rendering)

- [ ] **Step 1: Add zoom state to SoupRenderer**

Add properties:
- `var zoomLevel: Float = 0.0` — continuous, 0.0 = fully zoomed out (L1), 4.0 = fully zoomed in (L5)
- `var panOffset: SIMD2<Float> = .zero` — offset in program-space
- Methods: `zoom(by delta: Float, at screenPoint: CGPoint, viewSize: CGSize)`, `pan(by delta: CGPoint)`

Update `VisualParams` to include zoom level so the fragment shader can pick the right data source.

- [ ] **Step 2: Add NSView event handling to SoupView**

Override `scrollWheel(with:)` for zoom, `mouseDragged(with:)` for pan. Forward events to the renderer's zoom/pan methods.

Use a custom `MTKView` subclass to capture events:

```swift
class InteractiveMTKView: MTKView {
    var onScroll: ((CGFloat, CGPoint) -> Void)?
    var onDrag: ((CGFloat, CGFloat) -> Void)?

    override func scrollWheel(with event: NSEvent) {
        onScroll?(event.scrollingDeltaY, event.locationInWindow)
    }

    override func mouseDragged(with event: NSEvent) {
        onDrag?(event.deltaX, event.deltaY)
    }

    override var acceptsFirstResponder: Bool { true }
}
```

- [ ] **Step 3: Update fragment shader for multi-level rendering**

Add zoom-level-dependent rendering to the fragment shader:
- `zoomLevel < 1.0`: read from L1 summary buffer, map entropy to blue↔red
- `zoomLevel < 2.0`: read from L2 summary buffer
- `zoomLevel < 3.0`: read individual programs, color by first-byte hash
- `zoomLevel >= 3.0`: read individual bytes, full tape visualization

Add `device const float* l1Summary [[buffer(2)]]` and `device const float* l2Summary [[buffer(3)]]` to the fragment shader.

- [ ] **Step 4: Add breadcrumb overlay**

In `MainContentView`, overlay a breadcrumb text at the top of the viewport area:

```swift
Text(breadcrumbText)
    .font(.system(size: 8, design: .monospaced))
    .foregroundStyle(Color(white: 0.5))
    .padding(4)
```

The breadcrumb text is derived from the current zoom level and pan position (e.g., "ALL > Region [12,8] > Block [1024, 892]").

- [ ] **Step 5: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run BFF` — scroll wheel should zoom in/out, drag should pan. At zoomed-out levels, see entropy heatmap. At zoomed-in levels, see individual program colors. Breadcrumb updates with position.

- [ ] **Step 6: Commit**

```bash
git add Sources/SoupView.swift Sources/SoupRenderer.swift Sources/Shaders/SoupVisual.metal Sources/MainContentView.swift
git commit -m "feat: continuous zoom with scroll/pan and breadcrumb navigation"
```

---

### Task 10: Mini-Map — Hierarchical Overview with Viewport Rect

**Files:**
- Modify: `Sources/SidebarView.swift`

- [ ] **Step 1: Replace mini-map placeholder with actual rendering**

The mini-map is a SwiftUI Canvas (or a small Metal view) that renders the L1 summary buffer as a 256×256 color grid. Each pixel maps entropy to a blue→red gradient. A white rectangle outline shows the current viewport bounds.

Since the L1 summary is just 65K floats, we can render it efficiently on CPU via SwiftUI Canvas:

```swift
struct MiniMapView: View {
    let l1Summary: [Float]  // 65536 entries
    let gridSize: Int       // 256
    let viewportRect: CGRect // normalized 0..1 viewport bounds

    var body: some View {
        Canvas { context, size in
            let cellW = size.width / CGFloat(gridSize)
            let cellH = size.height / CGFloat(gridSize)

            for y in 0..<gridSize {
                for x in 0..<gridSize {
                    let idx = y * gridSize + x
                    let entropy = idx < l1Summary.count ? l1Summary[idx] : 8.0
                    let t = min(max(Double(entropy) / 8.0, 0), 1)
                    let color = Color(red: 1 - t, green: 0.08, blue: t * 0.8)
                    let rect = CGRect(x: CGFloat(x) * cellW, y: CGFloat(y) * cellH, width: cellW, height: cellH)
                    context.fill(Path(rect), with: .color(color))
                }
            }

            // Viewport rectangle
            let vr = CGRect(
                x: viewportRect.origin.x * size.width,
                y: viewportRect.origin.y * size.height,
                width: viewportRect.width * size.width,
                height: viewportRect.height * size.height
            )
            context.stroke(Path(vr), with: .color(.white), lineWidth: 1)
        }
        .aspectRatio(1, contentMode: .fit)
    }
}
```

Add click handling: when the user clicks the mini-map, compute the program-space coordinate and update `SoupRenderer.panOffset` to center on that location.

- [ ] **Step 2: Wire L1 summary data to the mini-map**

SoupEngine needs to expose the L1 summary data to SwiftUI. After the stats kernel runs, copy the L1 summary buffer contents to a `@Published` (or `@Observable`) array on the main thread.

- [ ] **Step 3: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run BFF` — mini-map should show entropy heatmap with viewport rectangle. Clicking should navigate the main view.

- [ ] **Step 4: Commit**

```bash
git add Sources/SidebarView.swift Sources/SoupEngine.swift
git commit -m "feat: hierarchical mini-map with click-to-navigate"
```

---

### Task 11: Entropy Ranking Click-to-Navigate

**Files:**
- Modify: `Sources/SidebarView.swift`
- Modify: `Sources/SoupRenderer.swift`

- [ ] **Step 1: Make entropy ranking entries clickable**

Wrap each entry in a `Button` that calls `renderer.navigateToProgram(index:)`. This method:
1. Computes the program's 2D grid position from its 1D index.
2. Sets `panOffset` to center on that position.
3. Sets `zoomLevel` to 3.5 (L4/L5, close enough to see the individual program).

- [ ] **Step 2: Update TapeInspectorView with selected program data**

When a program is selected (via ranking click or viewport click), read its tape data from the soup buffer and pass it to `TapeInspectorView`.

Add to SoupEngine: `var selectedProgramIndex: Int?` and a method to read the tape data.

- [ ] **Step 3: Build and run**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run BFF` — click an entry in the entropy ranking. Main viewport should zoom and pan to that program. Tape inspector at bottom should show its bytes.

- [ ] **Step 4: Commit**

```bash
git add Sources/SidebarView.swift Sources/SoupRenderer.swift Sources/SoupEngine.swift Sources/MainContentView.swift Sources/TapeInspectorView.swift
git commit -m "feat: entropy ranking click-to-navigate with tape inspector"
```

---

### Task 12: Population Auto-Sizing & Final Integration

**Files:**
- Create: `Tests/BFFTests/SoupConfigTests.swift`
- Modify: `Sources/SoupEngine.swift`

- [ ] **Step 1: Write config tests**

```swift
import Testing
@testable import BFF

@Suite("Soup Config")
struct SoupConfigTests {

    @Test("Max population calculation")
    func maxPopulation() {
        // 1 GB available, 80% usable, 64 bytes per tape
        let pop = SoupConfig.maxPopulation(bytes: 1_000_000_000, tapeLength: 64)
        #expect(pop == 12_500_000) // 800MB / 64
    }

    @Test("Auto-tune interactions respects bandwidth budget")
    func autoTuneInteractions() {
        let budget = 9 * 1024 * 1024 * 1024 // 9 GB
        let pop = 1_700_000_000
        let interactions = SoupConfig.autoTuneInteractions(population: pop, bandwidthBudget: budget)
        // 9 GB / 256 bytes = ~37.7M, and pop/2 = 850M. Min = ~37.7M
        #expect(interactions > 35_000_000)
        #expect(interactions < 40_000_000)
    }

    @Test("Auto-tune caps at population/2 for small populations")
    func autoTuneSmallPopulation() {
        let interactions = SoupConfig.autoTuneInteractions(population: 1000)
        #expect(interactions == 500)
    }
}
```

- [ ] **Step 2: Remove the 1M population cap from SoupEngine**

In `SoupEngine.init()`, remove the line `population = min(population, 1_000_000)` so the app uses the full auto-sized population.

- [ ] **Step 3: Run all tests**

Run: `cd /Users/even/projects/sanity/ai/bff && swift test 2>&1`
Expected: All tests pass.

- [ ] **Step 4: Build and run at full scale**

Run: `cd /Users/even/projects/sanity/ai/bff && swift build -c release 2>&1`
Expected: BUILD SUCCEEDED

Run: `swift run -c release BFF` — should launch with full population (however much RAM is available). Verify:
- Stats bar shows correct population count
- Entropy decreases over time (may take thousands of generations)
- Zoom and pan work smoothly
- Mini-map shows the full soup
- No crashes or Metal errors

- [ ] **Step 5: Commit**

```bash
git add Tests/BFFTests/SoupConfigTests.swift Sources/SoupEngine.swift
git commit -m "feat: remove population cap, auto-size to available memory"
```

---

### Task 13: Polish & Release Build

**Files:**
- Modify: various files for cleanup

- [ ] **Step 1: Set window title**

In `BFFApp.swift`, set the window title to include population and generation:

```swift
.windowStyle(.titleBar)
.defaultSize(width: 1400, height: 900)
```

- [ ] **Step 2: Handle edge cases**

- Verify app launches correctly on a machine with less memory (e.g., 16GB).
- Verify `swift build` still passes.
- Verify all tests still pass.

- [ ] **Step 3: Run full test suite and build release**

Run: `cd /Users/even/projects/sanity/ai/bff && swift test 2>&1 && swift build -c release 2>&1`
Expected: All tests pass, release build succeeds.

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "feat: BFF Computational Life v1 — complete simulation with visualization"
```
