import Foundation
import Metal
import MetalKit

@Observable
public final class SoupEngine {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let computePipeline: MTLComputePipelineState

    public let soupBuffer: MTLBuffer
    public let seedBuffer: MTLBuffer
    public let paramsBuffer: MTLBuffer

    public let config: SoupConfig
    public private(set) var generation: UInt64 = 0
    public let entropyTracker = EntropyTracker()

    private let frameSemaphore = DispatchSemaphore(value: 3)

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SoupError.noMetalDevice
        }
        self.device = device

        guard let queue = device.makeCommandQueue() else {
            throw SoupError.noCommandQueue
        }
        self.commandQueue = queue

        // Load Metal library from bundle resources
        guard let libURL = Bundle.module.url(forResource: "default", withExtension: "metallib") else {
            throw SoupError.noMetalLibrary
        }
        let library = try device.makeLibrary(URL: libURL)

        guard let function = library.makeFunction(name: "bff_step") else {
            throw SoupError.noKernelFunction("bff_step")
        }
        self.computePipeline = try device.makeComputePipelineState(function: function)

        // Configure population — cap at 1M for initial development
        // Use ProcessInfo.physicalMemory as a proxy on macOS (os_proc_available_memory is iOS-only)
        let availableMemory = ProcessInfo.processInfo.physicalMemory
        let tapeLength = SoupConfig.tapeDefault
        var population = SoupConfig.maxPopulation(bytes: Int(availableMemory), tapeLength: tapeLength)
        population = min(population, 1_000_000) // Will be removed in Task 12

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

        let threadgroupSize = MTLSize(width: 64, height: 1, depth: 1)
        let gridSize = MTLSize(width: config.interactionsPerFrame, height: 1, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
        encoder.endEncoding()

        generation += 1
    }

    public func waitForFrame() {
        frameSemaphore.wait()
    }

    public func signalFrame() {
        frameSemaphore.signal()
    }
}

// Must match SoupParams in Metal exactly (4 uint32s, tightly packed)
struct SoupParamsMetal {
    var population: UInt32
    var tapeLength: UInt32
    var maxSteps: UInt32
    var interactionsPerFrame: UInt32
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
