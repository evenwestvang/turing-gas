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

        // Read first 100 tapes and check entropy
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

        // Random 64-byte tapes should have entropy ~5.5-6.0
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

        // Hash entire soup before step (sample-based: hash every 1000th tape)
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

        // Check that some sampled tapes changed
        var changed = 0
        for (i, before) in beforeHashes {
            let after = Array(UnsafeBufferPointer(start: ptr + i * tapeLength, count: tapeLength))
            if after != before { changed += 1 }
        }
        // 500K interactions touch ~1M programs. With 1000 samples across the population,
        // we expect several hits.
        #expect(changed > 0, "No tapes changed after GPU step (\(beforeHashes.count) samples) — BFF kernel may not be working")
    }

    @Test("GPU stats compute produces valid L1 entropy values")
    func gpuStatsProduceValidEntropy() throws {
        let engine = try SoupEngine()

        // Dispatch stats
        let cb = engine.commandQueue.makeCommandBuffer()!
        engine.dispatchStats(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()

        // Read L1 summary buffer
        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)

        var nonZero = 0
        var sum: Float = 0
        var minVal: Float = .infinity
        var maxVal: Float = -.infinity
        for i in 0..<l1Count {
            let v = l1Ptr[i]
            if v > 0 {
                nonZero += 1
                sum += v
                minVal = min(minVal, v)
                maxVal = max(maxVal, v)
            }
        }

        #expect(nonZero > 0, "L1 summary is all zeros — stats kernel didn't produce data")

        let avg = sum / Float(nonZero)
        // Random data: per-block entropy should be ~5.0-6.5 (depends on block size)
        #expect(avg > 3.0, "L1 average entropy too low: \(avg)")
        #expect(avg < 8.1, "L1 average entropy too high: \(avg)")
        #expect(maxVal <= 8.0, "L1 max entropy exceeds theoretical max: \(maxVal)")
    }

    @Test("EntropyTracker updates from soup pointer")
    func entropyTrackerUpdates() throws {
        let engine = try SoupEngine()

        // First dispatch stats to populate L1
        let cb1 = engine.commandQueue.makeCommandBuffer()!
        engine.dispatchStats(commandBuffer: cb1)
        cb1.commit()
        cb1.waitUntilCompleted()

        // Now update entropy tracker (CPU-side sampling)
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

        // Entropy of random data should be high
        #expect(engine.entropyTracker.globalEntropy > 5.0, "Global entropy too low: \(engine.entropyTracker.globalEntropy)")
        #expect(engine.entropyTracker.globalEntropy < 7.0, "Global entropy too high: \(engine.entropyTracker.globalEntropy)")

        // Compression ratio of random data should be near 1.0 (incompressible)
        #expect(engine.entropyTracker.compressionRatio > 0.9, "Compression ratio too low: \(engine.entropyTracker.compressionRatio)")

        // Should have entropy history
        #expect(engine.entropyTracker.entropyHistory.count == 1)

        // Should have instruction frequencies (BFF commands in random data)
        #expect(!engine.entropyTracker.instructionFrequencies.isEmpty, "No instruction frequencies found")

        // Should have top programs ranked
        #expect(engine.entropyTracker.topPrograms.count > 0, "No top programs ranked")
    }

    @Test("Full frame simulation: stats + step + entropy tracker")
    func fullFrameSimulation() throws {
        let engine = try SoupEngine()

        // Simulate what SoupRenderer.draw() does for the first frame
        let cb = engine.commandQueue.makeCommandBuffer()!

        // Frame 0: compute stats BEFORE step (to see initial state)
        engine.dispatchStats(commandBuffer: cb)
        engine.step(commandBuffer: cb)

        cb.commit()
        cb.waitUntilCompleted()

        // Run 29 more steps so generation counter updates (throttled to every 30)
        for _ in 0..<29 {
            let cb2 = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb2)
            cb2.commit()
            cb2.waitUntilCompleted()
        }

        // Now do what the completedHandler does: update entropy tracker and copy L1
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

        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
        let l1Data = Array(UnsafeBufferPointer(start: l1Ptr, count: l1Count))

        // Verify all pieces populated
        #expect(engine.generation == 30)
        #expect(engine.entropyTracker.globalEntropy > 0)
        #expect(engine.entropyTracker.topPrograms.count > 0)
        #expect(!engine.entropyTracker.instructionFrequencies.isEmpty)

        // L1 data should have non-zero values
        let nonZeroL1 = l1Data.filter { $0 > 0 }.count
        #expect(nonZeroL1 > 0, "L1 summary data is empty after frame")

        // Verify L1 values are in valid entropy range [0, 8]
        let maxL1 = l1Data.max() ?? 0
        #expect(maxL1 <= 8.001, "L1 value exceeds max Shannon entropy: \(maxL1)")
    }

    @Test("Read tape data returns valid bytes")
    func readTapeData() throws {
        let engine = try SoupEngine()

        let tape = engine.readTapeData(programIndex: 0)
        #expect(tape != nil)
        #expect(tape!.count == 64)

        // Random data — at least some non-zero bytes
        let nonZero = tape!.filter { $0 != 0 }.count
        #expect(nonZero > 0, "Tape is all zeros")

        // Out of bounds returns nil
        let oob = engine.readTapeData(programIndex: engine.config.population + 1)
        #expect(oob == nil)
    }

    @Test("Multiple frames maintain valid state")
    func multipleFrames() throws {
        let engine = try SoupEngine()

        // Run 30 frames (generation updates every 30 steps)
        for f in 0..<30 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            if f == 0 {
                engine.dispatchStats(commandBuffer: cb)
            }
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        #expect(engine.generation == 30)

        // Run stats after 10 frames
        let cb = engine.commandQueue.makeCommandBuffer()!
        engine.dispatchStats(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()

        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
        let nonZero = (0..<l1Count).filter { l1Ptr[$0] > 0 }.count
        #expect(nonZero > 0, "L1 summary empty after 10 frames")
    }

    @Test("Frame timing completes in reasonable time")
    func frameTiming() throws {
        let engine = try SoupEngine()

        // Warmup
        let w = engine.commandQueue.makeCommandBuffer()!
        engine.step(commandBuffer: w)
        w.commit()
        w.waitUntilCompleted()

        // Benchmark 10 frames
        let n = 10
        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<n {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        let msPerFrame = (CFAbsoluteTimeGetCurrent() - start) / Double(n) * 1000.0

        // Debug builds are slower and large populations (160M) are memory-heavy.
        // Just verify it completes without crashing. Release build benchmarks are more meaningful.
        #expect(msPerFrame < 2000, "Frame time \(msPerFrame)ms — something is seriously wrong")
    }
}
