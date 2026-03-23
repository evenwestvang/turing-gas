import Testing
import Metal
@testable import BFF

@Suite("Metal Integration")
struct MetalIntegrationTests {

    @Test("SoupEngine initializes with valid Metal state")
    func engineInit() throws {
        let engine = try SoupEngine()

        #expect(engine.config.population > 0)
        #expect(engine.config.tapeLength == 64)
        #expect(engine.config.stepsPerInteraction == 256)
        #expect(engine.config.interactionsPerFrame > 0)
        #expect(engine.config.interactionsPerFrame <= 500_000)
        #expect(engine.generation == 0)
    }

    @Test("Initial soup buffer contains random data")
    func initialSoupIsRandom() throws {
        let engine = try SoupEngine()
        let tapeLength = engine.config.tapeLength
        let population = engine.config.population

        let ptr = engine.soupBuffer.contents().bindMemory(
            to: UInt8.self,
            capacity: population * tapeLength
        )

        var totalEntropy = 0.0
        let sampleCount = 100
        for i in 0..<sampleCount {
            let tape = Array(UnsafeBufferPointer(start: ptr + i * tapeLength, count: tapeLength))
            totalEntropy += EntropyTracker.shannonEntropy(tape)
        }
        let avgEntropy = totalEntropy / Double(sampleCount)

        #expect(avgEntropy > 4.0, "Expected high entropy for random data, got \(avgEntropy)")
        #expect(avgEntropy < 7.0, "Entropy suspiciously high: \(avgEntropy)")
    }

    @Test("GPU BFF step executes and modifies soup")
    func gpuStepModifiesSoup() throws {
        let engine = try SoupEngine()
        let tapeLength = engine.config.tapeLength
        let population = engine.config.population
        let ptr = engine.soupBuffer.contents().bindMemory(
            to: UInt8.self,
            capacity: population * tapeLength
        )

        let sampleStride = max(1, population / 1000)
        var beforeHashes: [Int: [UInt8]] = [:]
        for i in stride(from: 0, to: population, by: sampleStride) {
            beforeHashes[i] = Array(UnsafeBufferPointer(start: ptr + i * tapeLength, count: tapeLength))
        }

        // Run 30 GPU steps so the throttled generation counter updates
        for _ in 0..<30 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        #expect(engine.generation == 30)

        var changed = 0
        for (i, before) in beforeHashes {
            let after = Array(UnsafeBufferPointer(start: ptr + i * tapeLength, count: tapeLength))
            if after != before { changed += 1 }
        }
        #expect(changed > 0, "No tapes changed after GPU step (\(beforeHashes.count) samples)")
    }

    @Test("CPU L1 stats produce valid compression ratios")
    func cpuL1StatsProduceValidRatios() throws {
        let engine = try SoupEngine()

        engine.populateL1FromCPU()

        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)

        var nonZero = 0
        var sum: Float = 0
        var maxVal: Float = -.infinity
        var minVal: Float = .infinity
        for i in 0..<l1Count {
            let v = l1Ptr[i]
            if v > 0 {
                nonZero += 1
                sum += v
                maxVal = max(maxVal, v)
                minVal = min(minVal, v)
            }
        }

        #expect(nonZero > 0, "L1 summary is all zeros")
        let avg = sum / Float(nonZero)
        // Random data: LZ4 compression ratio ~0.95-1.05 (near incompressible)
        #expect(avg > 0.5, "L1 avg compression ratio too low for random data: \(avg)")
        #expect(avg <= 1.5, "L1 avg compression ratio too high: \(avg)")
        #expect(minVal >= 0.0, "L1 has negative compression ratio: \(minVal)")
    }

    @Test("EntropyTracker updates from soup pointer")
    func entropyTrackerUpdates() throws {
        let engine = try SoupEngine()

        let ptr = engine.soupBuffer.contents().bindMemory(
            to: UInt8.self,
            capacity: engine.config.population * engine.config.tapeLength
        )
        engine.entropyTracker.update(
            soupPointer: ptr,
            population: engine.config.population,
            tapeLength: engine.config.tapeLength,
            generation: 0
        )

        #expect(engine.entropyTracker.globalEntropy > 5.0, "Global entropy too low: \(engine.entropyTracker.globalEntropy)")
        #expect(engine.entropyTracker.globalEntropy < 7.0, "Global entropy too high: \(engine.entropyTracker.globalEntropy)")
        #expect(engine.entropyTracker.compressionRatio > 0.9, "Compression ratio too low: \(engine.entropyTracker.compressionRatio)")
        #expect(engine.entropyTracker.entropyHistory.count == 1)
        #expect(!engine.entropyTracker.instructionFrequencies.isEmpty, "No instruction frequencies found")
        #expect(engine.entropyTracker.topPrograms.count > 0, "No top programs ranked")
    }

    @Test("Full frame simulation: step + CPU stats + entropy tracker")
    func fullFrameSimulation() throws {
        let engine = try SoupEngine()

        // Run 30 steps so generation updates
        for _ in 0..<30 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // CPU stats
        engine.populateL1FromCPU()

        let ptr = engine.soupBuffer.contents().bindMemory(
            to: UInt8.self,
            capacity: engine.config.population * engine.config.tapeLength
        )
        engine.entropyTracker.update(
            soupPointer: ptr,
            population: engine.config.population,
            tapeLength: engine.config.tapeLength,
            generation: engine.generation
        )

        engine.updateActivityMetric()

        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
        let l1Data = Array(UnsafeBufferPointer(start: l1Ptr, count: l1Count))

        #expect(engine.generation == 30)
        #expect(engine.entropyTracker.globalEntropy > 0)
        #expect(engine.entropyTracker.topPrograms.count > 0)
        #expect(!engine.entropyTracker.instructionFrequencies.isEmpty)

        let nonZeroL1 = l1Data.filter { $0 > 0 }.count
        #expect(nonZeroL1 > 0, "L1 summary data is empty")
        let maxL1 = l1Data.max() ?? 0
        #expect(maxL1 <= 8.001, "L1 value exceeds max Shannon entropy: \(maxL1)")
    }

    @Test("Read tape data returns valid bytes")
    func readTapeData() throws {
        let engine = try SoupEngine()

        let tape = engine.readTapeData(programIndex: 0)
        #expect(tape != nil)
        #expect(tape!.count == 64)

        let nonZero = tape!.filter { $0 != 0 }.count
        #expect(nonZero > 0, "Tape is all zeros")

        let oob = engine.readTapeData(programIndex: engine.config.population + 1)
        #expect(oob == nil)
    }

    @Test("Multiple frames maintain valid state")
    func multipleFrames() throws {
        let engine = try SoupEngine()

        for _ in 0..<30 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        #expect(engine.generation == 30)

        engine.populateL1FromCPU()

        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
        let nonZero = (0..<l1Count).filter { l1Ptr[$0] > 0 }.count
        #expect(nonZero > 0, "L1 summary empty after 30 frames")
    }

    @Test("Frame timing completes in reasonable time")
    func frameTiming() throws {
        let engine = try SoupEngine()

        // Warmup
        let w = engine.commandQueue.makeCommandBuffer()!
        engine.step(commandBuffer: w)
        w.commit()
        w.waitUntilCompleted()

        let n = 10
        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<n {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        let msPerFrame = (CFAbsoluteTimeGetCurrent() - start) / Double(n) * 1000.0

        #expect(msPerFrame < 2000, "Frame time \(msPerFrame)ms — something is seriously wrong")
    }
}
