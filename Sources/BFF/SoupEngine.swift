import Foundation
import Metal
import MetalKit
import CoreGraphics
import Compression

@Observable
public final class SoupEngine {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let computePipeline: MTLComputePipelineState

    public let soupBuffer: MTLBuffer
    public let seedBuffer: MTLBuffer
    public let paramsBuffer: MTLBuffer
    public let activityBuffer: MTLBuffer  // per-interaction BFF instruction counts

    // Double-buffered L1: CPU writes to one, GPU reads the other, swap on completion
    public let l1Buffers: [MTLBuffer]  // two 256*256 float buffers
    @ObservationIgnored
    private var l1ReadIndex: Int = 0  // GPU reads this one
    public var l1SummaryBuffer: MTLBuffer { l1Buffers[l1ReadIndex] }

    // Mini-map image built from L1 data
    public var miniMapImage: CGImage? = nil

    public let config: SoupConfig

    /// Total pairings (interactions) computed so far.
    public private(set) var totalPairings: UInt64 = 0
    @ObservationIgnored
    private var _rawPairings: UInt64 = 0

    /// Legacy generation counter (dispatch count, not biologically meaningful).
    public private(set) var generation: UInt64 = 0
    @ObservationIgnored
    private var _rawGeneration: UInt64 = 0

    /// If set, frames are saved as PNGs to this directory.
    public var recordingDir: String? = nil

    public let entropyTracker = EntropyTracker()
    public let zoomState = ZoomState()
    public var selectedProgramIndex: Int? = nil

    /// Average BFF instructions executed per interaction (out of maxSteps).
    public var computationalActivity: Double = 0.0
    /// Activity history for charting (activity % per stats update).
    public var activityHistory: [Double] = []
    /// Pairings per second (the real throughput metric).
    public var pairingsPerSecond: Double = 0.0
    @ObservationIgnored
    private var lastPairingsTimestamp: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    @ObservationIgnored
    private var lastPairingsCount: UInt64 = 0

    // Grid dimensions for L1 population
    let gridWidth: Int

    public init(
        pairingMode: PairingMode = .geometric,
        maxSteps: Int = SoupConfig.stepsDefault,
        populationOverride: Int? = nil,
        executionMode: ExecutionMode = .competition,
        tapeLength: Int = SoupConfig.tapeDefault
    ) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw SoupError.noMetalDevice
        }
        self.device = device

        guard let queue = device.makeCommandQueue() else {
            throw SoupError.noCommandQueue
        }
        self.commandQueue = queue

        // Compile Metal shaders from source (SPM doesn't compile .metal into .metallib)
        let bffLibrary = try Self.compileShader(device: device, resourceName: "BFFKernel")
        guard let function = bffLibrary.makeFunction(name: "bff_step") else {
            throw SoupError.noKernelFunction("bff_step")
        }
        self.computePipeline = try device.makeComputePipelineState(function: function)

        // Configure population
        let availableMemory = ProcessInfo.processInfo.physicalMemory
        let population: Int
        if let override = populationOverride {
            population = min(override, SoupConfig.maxPopulation(bytes: Int(availableMemory), tapeLength: tapeLength))
        } else {
            population = SoupConfig.maxPopulation(bytes: Int(availableMemory), tapeLength: tapeLength)
        }

        self.gridWidth = Int(ceil(sqrt(Double(population))))

        let soupSize = population * tapeLength
        guard let soupBuf = device.makeBuffer(length: soupSize, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(soupSize)
        }
        self.soupBuffer = soupBuf

        // Fill with random BFF instructions. Every byte is a valid opcode.
        // + and - cycle within the instruction set, so non-BFF bytes never appear.
        let bffOpcodes: [UInt8] = [43, 44, 45, 46, 60, 62, 91, 93, 123, 125]
        let ptr = soupBuf.contents().bindMemory(to: UInt8.self, capacity: soupSize)
        for i in 0..<soupSize {
            ptr[i] = bffOpcodes[Int(arc4random_uniform(10))]
        }

        // Seed buffer for PCG RNG — auto-tune interactions to keep GPU budget constant
        let interactions = SoupConfig.autoTuneInteractions(population: population, maxSteps: maxSteps)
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
        let gridHeight = (population + self.gridWidth - 1) / self.gridWidth
        var opts: UInt32 = 0
        // Fixed budget compute enabled by default in competition mode
        if executionMode == .competition { opts |= 1 }
        var params = SoupParamsMetal(
            population: UInt32(population),
            tapeLength: UInt32(tapeLength),
            maxSteps: UInt32(maxSteps),
            interactionsPerFrame: UInt32(interactions),
            gridWidth: UInt32(self.gridWidth),
            gridHeight: UInt32(gridHeight),
            pairingMode: pairingMode.rawValue,
            executionMode: executionMode.rawValue,
            options: opts
        )
        guard let paramsBuf = device.makeBuffer(bytes: &params, length: MemoryLayout<SoupParamsMetal>.stride, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(MemoryLayout<SoupParamsMetal>.stride)
        }
        self.paramsBuffer = paramsBuf

        // Double-buffered L1 summary (CPU writes one, GPU reads the other)
        let l1Count = 256 * 256
        let l1Size = l1Count * MemoryLayout<Float>.stride
        guard let l1A = device.makeBuffer(length: l1Size, options: .storageModeShared),
              let l1B = device.makeBuffer(length: l1Size, options: .storageModeShared) else {
            throw SoupError.bufferAllocationFailed(l1Size)
        }
        self.l1Buffers = [l1A, l1B]

        self.config = SoupConfig(
            population: population,
            tapeLength: tapeLength,
            stepsPerInteraction: maxSteps,
            interactionsPerFrame: interactions,
            pairingMode: pairingMode,
            executionMode: executionMode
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
        generation = _rawGeneration
        _rawPairings += UInt64(config.interactionsPerFrame)
        totalPairings = _rawPairings
    }

    /// Read activity counts and compute average. Call from completion handler.
    public func updateActivityMetric() {
        let interactions = config.interactionsPerFrame
        let ptr = activityBuffer.contents().bindMemory(to: UInt32.self, capacity: interactions)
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

        let maxSteps = Double(config.stepsPerInteraction)
        let pct = maxSteps > 0 ? avg / maxSteps * 100.0 : 0
        activityHistory.append(pct)
        if activityHistory.count > 1000 { activityHistory.removeFirst() }

        // Pairings/sec
        let now = CFAbsoluteTimeGetCurrent()
        let dt = now - lastPairingsTimestamp
        if dt > 0.1 {
            let dp = Double(totalPairings - lastPairingsCount)
            pairingsPerSecond = dp / dt
            lastPairingsTimestamp = now
            lastPairingsCount = totalPairings
        }
    }

    /// Populate L1 summary buffer with block-level compression ratios.
    /// For each cell, sample 16 programs, concatenate tapes (1KB), compress with LZ4.
    /// Low ratio = self-similar (replicators), high ratio = diverse (random noise).
    /// Builds into local array then copies atomically to avoid shader tearing.
    public func populateL1FromCPU() {
        let population = config.population
        let tapeLength = config.tapeLength
        let ptr = soupBuffer.contents().bindMemory(to: UInt8.self, capacity: population * tapeLength)
        let gw = gridWidth
        let gh = (population + gw - 1) / gw
        let samplesPerCell = 16
        let blockSize = samplesPerCell * tapeLength  // 1024 bytes
        let l1Count = 256 * 256

        var l1Data = [Float](repeating: 1.0, count: l1Count)
        var blockData = [UInt8](repeating: 0, count: blockSize)
        let compBufSize = blockSize + blockSize / 10 + 64
        var compressedData = [UInt8](repeating: 0, count: compBufSize)

        for cy in 0..<256 {
            let progY0 = cy * gh / 256
            let progY1 = min((cy + 1) * gh / 256, gh)
            let cellH = max(1, progY1 - progY0)

            for cx in 0..<256 {
                let progX0 = cx * gw / 256
                let progX1 = min((cx + 1) * gw / 256, gw)
                let cellW = max(1, progX1 - progX0)

                var offset = 0
                for _ in 0..<samplesPerCell {
                    let px = progX0 + Int.random(in: 0..<cellW)
                    let py = progY0 + Int.random(in: 0..<cellH)
                    let idx = py * gw + px
                    guard idx < population else { continue }

                    let base = idx * tapeLength
                    blockData.withUnsafeMutableBufferPointer { buf in
                        memcpy(buf.baseAddress! + offset, ptr + base, tapeLength)
                    }
                    offset += tapeLength
                }

                guard offset > 0 else { continue }

                let compressedSize = compression_encode_buffer(
                    &compressedData, compBufSize,
                    &blockData, offset,
                    nil,
                    COMPRESSION_LZ4
                )

                if compressedSize > 0 {
                    l1Data[cy * 256 + cx] = Float(compressedSize) / Float(offset)
                }
            }
        }

        // Diagnostic: 8 row-band averages to pinpoint horizontal banding
        let bands = 8
        var bandAvgs = [Float](repeating: 0, count: bands)
        for b in 0..<bands {
            let y0 = b * 256 / bands
            let y1 = (b + 1) * 256 / bands
            var sum: Float = 0
            var count = 0
            for cy in y0..<y1 {
                for cx in 0..<256 {
                    sum += l1Data[cy * 256 + cx]
                    count += 1
                }
            }
            bandAvgs[b] = count > 0 ? sum / Float(count) : 0
        }
        let minVal = l1Data.min() ?? 0
        let maxVal = l1Data.max() ?? 0
        let bandStr = bandAvgs.enumerated().map { "b\($0.offset)=\(String(format: "%.4f", $0.element))" }.joined(separator: " ")
        print("[L1 diag] grid=\(gw)×\(gh) pop=\(population) range=[\(String(format: "%.4f", minVal)), \(String(format: "%.4f", maxVal))] \(bandStr)")

        // Write to the INACTIVE buffer, then swap — GPU never reads a partially-written buffer
        let writeIndex = 1 - l1ReadIndex
        let l1Ptr = l1Buffers[writeIndex].contents().bindMemory(to: Float.self, capacity: l1Count)
        _ = l1Data.withUnsafeBufferPointer { src in
            memcpy(l1Ptr, src.baseAddress!, l1Count * MemoryLayout<Float>.stride)
        }
        l1ReadIndex = writeIndex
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

// Must match SoupParams in Metal exactly (9 uint32s, tightly packed)
struct SoupParamsMetal {
    var population: UInt32
    var tapeLength: UInt32
    var maxSteps: UInt32
    var interactionsPerFrame: UInt32
    var gridWidth: UInt32
    var gridHeight: UInt32
    var pairingMode: UInt32
    var executionMode: UInt32
    var options: UInt32         // bit 0: fixedBudgetCompute (efficient programs spread more)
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
