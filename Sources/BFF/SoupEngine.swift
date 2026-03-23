import Foundation
import Metal
import MetalKit
import CoreGraphics

@Observable
public final class SoupEngine {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let statsQueue: MTLCommandQueue  // separate queue so stats don't block rendering
    public let computePipeline: MTLComputePipelineState

    public let soupBuffer: MTLBuffer
    public let seedBuffer: MTLBuffer
    public let paramsBuffer: MTLBuffer
    public let activityBuffer: MTLBuffer  // per-interaction BFF instruction counts

    // Summary buffers for hierarchical visualization
    public let l1SummaryBuffer: MTLBuffer  // 256*256 = 65536 floats
    public let l2SummaryBuffer: MTLBuffer  // 1024*1024 = 1048576 floats
    let l1Pipeline: MTLComputePipelineState
    let l2Pipeline: MTLComputePipelineState
    let l1BlockSize: Int  // programs per L1 block
    let l2BlockSize: Int  // programs per L2 block

    // Mini-map image built from L1 data (replaces raw array for performance)
    public var miniMapImage: CGImage? = nil

    public let config: SoupConfig

    /// Generation counter visible to SwiftUI — updated every 30 steps to avoid
    /// triggering 120 re-renders/sec of the entire view tree.
    public private(set) var generation: UInt64 = 0
    @ObservationIgnored
    private var _rawGeneration: UInt64 = 0

    public let entropyTracker = EntropyTracker()
    public let zoomState = ZoomState()
    public var selectedProgramIndex: Int? = nil

    /// Average BFF instructions executed per interaction (out of maxSteps).
    /// For random noise: ~10/256 ≈ 3.9%. Self-replicators push this much higher.
    public var computationalActivity: Double = 0.0

    /// Rolling average frame time in ms — updated sparingly to avoid churn.
    @ObservationIgnored
    public var frameTimeMs: Double = 0.0
    /// Published frame time — updated every 30 frames.
    public var displayedFrameTimeMs: Double = 0.0


    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SoupError.noMetalDevice
        }
        self.device = device

        guard let queue = device.makeCommandQueue(),
              let statsQ = device.makeCommandQueue() else {
            throw SoupError.noCommandQueue
        }
        self.commandQueue = queue
        self.statsQueue = statsQ

        // Compile Metal shaders from source (SPM doesn't compile .metal into .metallib)
        let bffLibrary = try Self.compileShader(device: device, resourceName: "BFFKernel")
        guard let function = bffLibrary.makeFunction(name: "bff_step") else {
            throw SoupError.noKernelFunction("bff_step")
        }
        self.computePipeline = try device.makeComputePipelineState(function: function)

        // Stats compute pipelines
        let statsLibrary = try Self.compileShader(device: device, resourceName: "StatsKernel")
        guard let l1Func = statsLibrary.makeFunction(name: "compute_l1_summary"),
              let l2Func = statsLibrary.makeFunction(name: "compute_l2_summary") else {
            throw SoupError.noKernelFunction("compute_l1/l2_summary")
        }
        self.l1Pipeline = try device.makeComputePipelineState(function: l1Func)
        self.l2Pipeline = try device.makeComputePipelineState(function: l2Func)

        // Configure population to auto-size based on available memory
        let availableMemory = ProcessInfo.processInfo.physicalMemory
        let tapeLength = SoupConfig.tapeDefault
        let population = SoupConfig.maxPopulation(bytes: Int(availableMemory), tapeLength: tapeLength)

        let soupSize = population * tapeLength
        guard let soupBuf = device.makeBuffer(length: soupSize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(soupSize)
        }
        self.soupBuffer = soupBuf

        // Fill with random bytes
        arc4random_buf(soupBuf.contents(), soupSize)

        // Seed buffer for PCG RNG
        let interactions = SoupConfig.autoTuneInteractions(population: population)
        let seedSize = interactions * MemoryLayout<SIMD2<UInt32>>.stride
        guard let seedBuf = device.makeBuffer(length: seedSize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(seedSize)
        }
        self.seedBuffer = seedBuf
        arc4random_buf(seedBuf.contents(), seedSize)

        // Activity counts buffer (one uint32 per interaction)
        let activitySize = interactions * MemoryLayout<UInt32>.stride
        guard let actBuf = device.makeBuffer(length: activitySize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(activitySize)
        }
        self.activityBuffer = actBuf

        // Params buffer
        var params = SoupParamsMetal(
            population: UInt32(population),
            tapeLength: UInt32(tapeLength),
            maxSteps: UInt32(SoupConfig.stepsDefault),
            interactionsPerFrame: UInt32(interactions)
        )
        guard let paramsBuf = device.makeBuffer(bytes: &params, length: MemoryLayout<SoupParamsMetal>.stride, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(MemoryLayout<SoupParamsMetal>.stride)
        }
        self.paramsBuffer = paramsBuf

        // Summary buffers
        let l1Count = 256 * 256  // 65536
        let l2Count = 1024 * 1024 // 1048576
        self.l1BlockSize = max(1, population / l1Count)
        self.l2BlockSize = max(1, population / l2Count)

        guard let l1Buf = device.makeBuffer(length: l1Count * MemoryLayout<Float>.stride, options: .storageModeShared),
              let l2Buf = device.makeBuffer(length: l2Count * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(l1Count * 4)
        }
        self.l1SummaryBuffer = l1Buf
        self.l2SummaryBuffer = l2Buf

        self.config = SoupConfig(
            population: population,
            tapeLength: tapeLength,
            stepsPerInteraction: SoupConfig.stepsDefault,
            interactionsPerFrame: interactions
        )
    }

    public func step(commandBuffer: MTLCommandBuffer) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(computePipeline)
        encoder.setBuffer(soupBuffer, offset: 0, index: 0)
        encoder.setBuffer(seedBuffer, offset: 0, index: 1)
        encoder.setBuffer(paramsBuffer, offset: 0, index: 2)
        encoder.setBuffer(activityBuffer, offset: 0, index: 3)

        let threadgroupSize = MTLSize(width: 64, height: 1, depth: 1)
        let gridSize = MTLSize(width: config.interactionsPerFrame, height: 1, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()

        _rawGeneration += 1
        // Only update the observable property every 30 steps (~2/sec at 60fps×2 steps)
        if _rawGeneration % 30 == 0 {
            generation = _rawGeneration
        }
    }

    /// Read activity counts and compute average. Call from completion handler.
    public func updateActivityMetric() {
        let interactions = config.interactionsPerFrame
        let ptr = activityBuffer.contents().bindMemory(to: UInt32.self, capacity: interactions)
        // Sample 10K interactions for speed
        let sampleCount = min(10_000, interactions)
        let stride = max(1, interactions / sampleCount)
        var total: UInt64 = 0
        var count = 0
        for i in Swift.stride(from: 0, to: interactions, by: stride) {
            total += UInt64(ptr[i])
            count += 1
        }
        let avg = count > 0 ? Double(total) / Double(count) : 0
        computationalActivity = avg
    }

    public func dispatchStats(commandBuffer: MTLCommandBuffer) {
        // L1 summary
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(l1Pipeline)
            encoder.setBuffer(soupBuffer, offset: 0, index: 0)
            encoder.setBuffer(l1SummaryBuffer, offset: 0, index: 1)
            var pop = UInt32(config.population)
            var tape = UInt32(config.tapeLength)
            var block = UInt32(l1BlockSize)
            encoder.setBytes(&pop, length: 4, index: 2)
            encoder.setBytes(&tape, length: 4, index: 3)
            encoder.setBytes(&block, length: 4, index: 4)
            let l1Count = 256 * 256
            encoder.dispatchThreads(
                MTLSize(width: l1Count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            encoder.endEncoding()
        }

        // L2 summary
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(l2Pipeline)
            encoder.setBuffer(soupBuffer, offset: 0, index: 0)
            encoder.setBuffer(l2SummaryBuffer, offset: 0, index: 1)
            var pop = UInt32(config.population)
            var tape = UInt32(config.tapeLength)
            var block = UInt32(l2BlockSize)
            encoder.setBytes(&pop, length: 4, index: 2)
            encoder.setBytes(&tape, length: 4, index: 3)
            encoder.setBytes(&block, length: 4, index: 4)
            let l2Count = 1024 * 1024
            encoder.dispatchThreads(
                MTLSize(width: l2Count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            encoder.endEncoding()
        }
    }

    public func readTapeData(programIndex: Int) -> [UInt8]? {
        guard programIndex >= 0 && programIndex < config.population else { return nil }
        let offset = programIndex * config.tapeLength
        let ptr = soupBuffer.contents().bindMemory(to: UInt8.self, capacity: config.population * config.tapeLength)
        return Array(UnsafeBufferPointer(start: ptr + offset, count: config.tapeLength))
    }

    /// Compile a .metal source file from the bundle into a MTLLibrary at runtime.
    static func compileShader(device: MTLDevice, resourceName: String) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: resourceName, withExtension: "metal") else {
            throw SoupError.noMetalLibrary
        }
        let source = try String(contentsOf: url)
        return try device.makeLibrary(source: source, options: nil)
    }

}

// Must match SoupParams in Metal exactly (4 uint32s, tightly packed)
struct SoupParamsMetal {
    var population: UInt32
    var tapeLength: UInt32
    var maxSteps: UInt32
    var interactionsPerFrame: UInt32
}

@Observable
public final class ZoomState {
    public var zoomLevel: Float = 0.0
    public var panOffset: SIMD2<Float> = .zero
    public var gridWidth: UInt32 = 0
    public var navigateRequest: SIMD2<Float>? = nil
    public var programNavigateRequest: Int? = nil

    public var breadcrumbText: String {
        let zoomPct = Int(zoomLevel / 4.0 * 100)
        let x = Int(panOffset.x)
        let y = Int(panOffset.y)
        if zoomLevel < 0.5 {
            return "Overview  (\(zoomPct)% zoom)"
        } else {
            return "pos (\(x), \(y))  (\(zoomPct)% zoom)"
        }
    }
}

public enum SoupError: Error, LocalizedError {
    case noMetalDevice
    case noCommandQueue
    case noMetalLibrary
    case noKernelFunction(String)
    case bufferAllocationFailed(Int)

    public var errorDescription: String? {
        switch self {
        case .noMetalDevice: return "No Metal device found"
        case .noCommandQueue: return "Failed to create command queue"
        case .noMetalLibrary: return "Failed to load Metal library from bundle"
        case .noKernelFunction(let name): return "Metal function '\(name)' not found"
        case .bufferAllocationFailed(let size): return "Failed to allocate buffer of \(size) bytes"
        }
    }
}
