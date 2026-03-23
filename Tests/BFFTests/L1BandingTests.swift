import Testing
import Metal
@testable import BFF

@Suite("L1 Banding Investigation")
struct L1BandingTests {

    /// Compute N row-band averages from L1 summary buffer.
    private func bandAverages(engine: SoupEngine, bands: Int = 8) -> [Float] {
        let l1Count = 256 * 256
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
        var avgs = [Float](repeating: 0, count: bands)
        for b in 0..<bands {
            let y0 = b * 256 / bands
            let y1 = (b + 1) * 256 / bands
            var sum: Float = 0
            var count = 0
            for cy in y0..<y1 {
                for cx in 0..<256 {
                    sum += l1Ptr[cy * 256 + cx]
                    count += 1
                }
            }
            avgs[b] = count > 0 ? sum / Float(count) : 0
        }
        return avgs
    }

    /// Row-by-row averages (256 values) for fine-grained analysis.
    private func rowAverages(engine: SoupEngine) -> [Float] {
        let l1Ptr = engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: 256 * 256)
        var avgs = [Float](repeating: 0, count: 256)
        for y in 0..<256 {
            var sum: Float = 0
            for x in 0..<256 { sum += l1Ptr[y * 256 + x] }
            avgs[y] = sum / 256.0
        }
        return avgs
    }

    /// Run N GPU steps in batches, with GPU sync before L1 read.
    private func runSteps(engine: SoupEngine, count: Int, batchSize: Int = 50) {
        for _ in 0..<(count / batchSize) {
            let cb = engine.commandQueue.makeCommandBuffer()!
            for _ in 0..<batchSize {
                engine.step(commandBuffer: cb)
            }
            cb.commit()
            cb.waitUntilCompleted()
        }
        let remainder = count % batchSize
        if remainder > 0 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            for _ in 0..<remainder {
                engine.step(commandBuffer: cb)
            }
            cb.commit()
            cb.waitUntilCompleted()
        }
        // Sync barrier
        if let sync = engine.commandQueue.makeCommandBuffer() {
            sync.commit()
            sync.waitUntilCompleted()
        }
    }

    private func reportBands(_ label: String, _ avgs: [Float]) {
        let bandStr = avgs.enumerated().map { "b\($0.offset)=\(String(format: "%.4f", $0.element))" }.joined(separator: " ")
        let spread = (avgs.max() ?? 0) - (avgs.min() ?? 0)
        print("[BAND] \(label): \(bandStr) spread=\(String(format: "%.6f", spread))")
    }

    /// Check if row averages show monotonic drift (top brighter than bottom).
    /// Returns (topHalfAvg, bottomHalfAvg, spread).
    private func checkMonotonicDrift(_ rows: [Float]) -> (top: Float, bottom: Float, spread: Float) {
        let mid = rows.count / 2
        let topAvg = rows[0..<mid].reduce(0, +) / Float(mid)
        let botAvg = rows[mid...].reduce(0, +) / Float(rows.count - mid)
        return (topAvg, botAvg, abs(topAvg - botAvg))
    }

    // ─── Real-app conditions: maxSteps=8192, full population ───

    @Test("Real app params: adjacent pairing, 1000 generations")
    func realApp_adjacent_1000gen() throws {
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=adjacent maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [100, 300, 500, 1000] {
            let prev = milestone == 100 ? 0 : [100, 300, 500, 1000][[100, 300, 500, 1000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.005, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }

    @Test("Real app params: geometric pairing, 1000 generations")
    func realApp_geometric_1000gen() throws {
        let engine = try SoupEngine(pairingMode: .geometric, maxSteps: 8192)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=geometric maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [100, 300, 500, 1000] {
            let prev = milestone == 100 ? 0 : [100, 300, 500, 1000][[100, 300, 500, 1000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.005, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }

    @Test("Real app params: random pairing, 1000 generations")
    func realApp_random_1000gen() throws {
        let engine = try SoupEngine(pairingMode: .random, maxSteps: 8192)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=random maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [100, 300, 500, 1000] {
            let prev = milestone == 100 ? 0 : [100, 300, 500, 1000][[100, 300, 500, 1000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.005, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }

    // ─── Small population (evolves faster, banding shows sooner) ───

    @Test("Small pop 131K adjacent: fast evolution banding check")
    func smallPop_adjacent() throws {
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192, populationOverride: 131_072)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=adjacent maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [500, 2000, 5000, 10000] {
            let prev = milestone == 500 ? 0 : [500, 2000, 5000, 10000][[500, 2000, 5000, 10000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.01, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }

    @Test("Power-of-2 population (2^27 = 134M) adjacent — no modulo bias possible")
    func pow2Pop_adjacent() throws {
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192, populationOverride: 1 << 27)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=adjacent maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [100, 300, 500, 1000] {
            let prev = milestone == 100 ? 0 : [100, 300, 500, 1000][[100, 300, 500, 1000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.005, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }

    @Test("Direct soup sampling: compare top vs bottom tape entropy")
    func directSoupSampling() throws {
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192)
        let pop = engine.config.population
        let tapeLen = engine.config.tapeLength
        print("[SOUP] pop=\(pop) running 1000 generations...")

        runSteps(engine: engine, count: 1000)

        let ptr = engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: pop * tapeLen)
        let gw = engine.gridWidth
        let gh = (pop + gw - 1) / gw

        // Sample 5000 programs from top quarter and bottom quarter of grid
        let sampleCount = 5000
        var topEntropies = [Double]()
        var botEntropies = [Double]()
        let topMaxRow = gh / 4
        let botMinRow = gh * 3 / 4

        for _ in 0..<sampleCount {
            let topRow = Int.random(in: 0..<topMaxRow)
            let topCol = Int.random(in: 0..<gw)
            let topIdx = topRow * gw + topCol
            if topIdx < pop {
                let tape = Array(UnsafeBufferPointer(start: ptr + topIdx * tapeLen, count: tapeLen))
                topEntropies.append(EntropyTracker.shannonEntropy(tape))
            }

            let botRow = Int.random(in: botMinRow..<gh)
            let botCol = Int.random(in: 0..<gw)
            let botIdx = botRow * gw + botCol
            if botIdx < pop {
                let tape = Array(UnsafeBufferPointer(start: ptr + botIdx * tapeLen, count: tapeLen))
                botEntropies.append(EntropyTracker.shannonEntropy(tape))
            }
        }

        let topAvg = topEntropies.reduce(0, +) / Double(topEntropies.count)
        let botAvg = botEntropies.reduce(0, +) / Double(botEntropies.count)
        print("[SOUP] top-quarter entropy: \(String(format: "%.6f", topAvg)) (\(topEntropies.count) samples)")
        print("[SOUP] bottom-quarter entropy: \(String(format: "%.6f", botAvg)) (\(botEntropies.count) samples)")
        print("[SOUP] delta: \(String(format: "%.6f", abs(topAvg - botAvg)))")
        #expect(abs(topAvg - botAvg) < 0.05, "Top vs bottom entropy gap: \(abs(topAvg - botAvg))")
    }

    @Test("Direct modification tracking: are top rows modified more than bottom?")
    func trackModifications() throws {
        // Use smaller pop for speed (131K = 2^17, evolves fast)
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192, populationOverride: 131_072)
        let pop = engine.config.population
        let tapeLen = engine.config.tapeLength
        let ptr = engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: pop * tapeLen)
        let gw = engine.gridWidth
        let gh = (pop + gw - 1) / gw
        print("[MOD] pop=\(pop) grid=\(gw)×\(gh)")

        // Save XOR checksum per program
        var checksums = [UInt8](repeating: 0, count: pop)
        for i in 0..<pop {
            var xor: UInt8 = 0
            for j in 0..<tapeLen { xor ^= ptr[i * tapeLen + j] }
            checksums[i] = xor
        }

        runSteps(engine: engine, count: 500)

        // Count modifications per row
        var modPerRow = [Int](repeating: 0, count: gh)
        var totalMods = 0
        for i in 0..<pop {
            var xor: UInt8 = 0
            for j in 0..<tapeLen { xor ^= ptr[i * tapeLen + j] }
            if xor != checksums[i] {
                modPerRow[i / gw] += 1
                totalMods += 1
            }
        }

        let topHalf = modPerRow[0..<(gh/2)].reduce(0, +)
        let botHalf = modPerRow[(gh/2)...].reduce(0, +)
        let topRate = Double(topHalf) / Double(gh / 2 * gw) * 100
        let botRate = Double(botHalf) / Double((gh - gh/2) * gw) * 100
        print("[MOD] Total modified: \(totalMods) / \(pop) (\(String(format: "%.2f", Double(totalMods)/Double(pop)*100))%)")
        print("[MOD] Top half: \(topHalf) (\(String(format: "%.2f", topRate))%), Bottom half: \(botHalf) (\(String(format: "%.2f", botRate))%)")
        print("[MOD] Ratio top/bottom: \(String(format: "%.4f", Double(topHalf) / Double(max(1, botHalf))))")

        // Report per-eighth
        let eighthH = gh / 8
        for b in 0..<8 {
            let start = b * eighthH
            let end = min((b + 1) * eighthH, gh)
            let count = modPerRow[start..<end].reduce(0, +)
            print("[MOD] band \(b) (rows \(start)-\(end)): \(count) modified")
        }

        #expect(Double(topHalf) / Double(max(1, botHalf)) < 1.1, "Modification bias: top=\(topHalf), bottom=\(botHalf)")
    }

    // ─── RNG distribution test (CPU simulation of GPU bounded_random) ───

    /// CPU implementation of PCG-XSH-RS matching the Metal kernel exactly.
    private func pcgRandom(_ state: inout (UInt32, UInt32)) -> UInt32 {
        let oldState = state.0
        state.0 = oldState &* 747796405 &+ state.1
        let word = ((oldState >> ((oldState >> 28) &+ 4)) ^ oldState) &* 277803737
        return (word >> 22) ^ word
    }

    /// CPU implementation of Lemire's bounded_random matching the Metal kernel.
    private func boundedRandom(_ state: inout (UInt32, UInt32), _ bound: UInt32) -> UInt32 {
        var m = UInt64(pcgRandom(&state)) &* UInt64(bound)
        var lo = UInt32(m & 0xFFFFFFFF)
        if lo < bound {
            let threshold = ((~bound) &+ 1) % bound
            while lo < threshold {
                m = UInt64(pcgRandom(&state)) &* UInt64(bound)
                lo = UInt32(m & 0xFFFFFFFF)
            }
        }
        return UInt32(m >> 32)
    }

    @Test("CPU RNG: bounded_random distribution matches uniform")
    func cpuRngDistribution() throws {
        let population: UInt32 = 167_772_160
        let numThreads = 15_625
        let generations = 1000
        let bins = 256

        // Initialize seeds the way the GPU does
        var seeds = [(UInt32, UInt32)]()
        for _ in 0..<numThreads {
            var s0 = UInt32.random(in: 0...UInt32.max)
            var s1 = UInt32.random(in: 0...UInt32.max)
            s1 |= 1  // Odd increment
            seeds.append((s0, s1))
        }

        // Histogram idxB selections into bins
        var histogram = [Int](repeating: 0, count: bins)
        let binSize = Int(population) / bins

        for gen in 0..<generations {
            for t in 0..<numThreads {
                var seed = seeds[t]
                let _ = boundedRandom(&seed, population)  // idxA (discarded)
                let idxB = boundedRandom(&seed, population)  // idxB
                // Consume one more RNG call to match GPU (dx/dy for adjacent would use more)
                let _ = pcgRandom(&seed)
                seeds[t] = seed

                let bin = min(Int(idxB) / binSize, bins - 1)
                histogram[bin] += 1
            }
        }

        let total = histogram.reduce(0, +)
        let expected = Double(total) / Double(bins)
        let topHalf = histogram[0..<(bins/2)].reduce(0, +)
        let botHalf = histogram[(bins/2)...].reduce(0, +)

        print("[RNG] Total selections: \(total), Expected per bin: \(String(format: "%.1f", expected))")
        print("[RNG] Top half: \(topHalf), Bottom half: \(botHalf)")
        print("[RNG] Ratio: \(String(format: "%.6f", Double(topHalf) / Double(botHalf)))")

        // Chi-squared test
        var chiSq: Double = 0
        for count in histogram {
            chiSq += pow(Double(count) - expected, 2) / expected
        }
        print("[RNG] Chi-squared: \(String(format: "%.2f", chiSq)) (df=\(bins-1), critical 95%=293.25)")

        // Top-vs-bottom should be very close to 1.0
        let ratio = Double(topHalf) / Double(botHalf)
        #expect(abs(ratio - 1.0) < 0.001, "RNG top/bottom ratio: \(ratio)")
    }

    @Test("Large-pop modification rate: sample-based top vs bottom")
    func largePop_modRate() throws {
        let engine = try SoupEngine(pairingMode: .random, maxSteps: 8192)
        let pop = engine.config.population
        let tapeLen = engine.config.tapeLength
        let ptr = engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: pop * tapeLen)
        let gw = engine.gridWidth
        let gh = (pop + gw - 1) / gw
        print("[MODRATE] pop=\(pop) grid=\(gw)×\(gh) tapeLen=\(tapeLen)")

        // Sample 20000 programs: 10000 from top quarter, 10000 from bottom quarter
        let sampleCount = 10_000
        struct Sample { let idx: Int; var checksum: UInt8 }

        var topSamples = [Sample]()
        var botSamples = [Sample]()

        for _ in 0..<sampleCount {
            let topRow = Int.random(in: 0..<(gh / 4))
            let topCol = Int.random(in: 0..<gw)
            let topIdx = topRow * gw + topCol
            if topIdx < pop {
                var xor: UInt8 = 0
                for j in 0..<tapeLen { xor ^= ptr[topIdx * tapeLen + j] }
                topSamples.append(Sample(idx: topIdx, checksum: xor))
            }

            let botRow = Int.random(in: (gh * 3 / 4)..<gh)
            let botCol = Int.random(in: 0..<gw)
            let botIdx = botRow * gw + botCol
            if botIdx < pop {
                var xor: UInt8 = 0
                for j in 0..<tapeLen { xor ^= ptr[botIdx * tapeLen + j] }
                botSamples.append(Sample(idx: botIdx, checksum: xor))
            }
        }

        print("[MODRATE] Top samples: \(topSamples.count), Bottom samples: \(botSamples.count)")

        // Run 1000 generations
        runSteps(engine: engine, count: 1000)

        // Check how many samples changed
        var topChanged = 0
        for s in topSamples {
            var xor: UInt8 = 0
            for j in 0..<tapeLen { xor ^= ptr[s.idx * tapeLen + j] }
            if xor != s.checksum { topChanged += 1 }
        }

        var botChanged = 0
        for s in botSamples {
            var xor: UInt8 = 0
            for j in 0..<tapeLen { xor ^= ptr[s.idx * tapeLen + j] }
            if xor != s.checksum { botChanged += 1 }
        }

        let topRate = Double(topChanged) / Double(topSamples.count) * 100
        let botRate = Double(botChanged) / Double(botSamples.count) * 100
        print("[MODRATE] Top quarter: \(topChanged)/\(topSamples.count) modified (\(String(format: "%.2f", topRate))%)")
        print("[MODRATE] Bottom quarter: \(botChanged)/\(botSamples.count) modified (\(String(format: "%.2f", botRate))%)")
        print("[MODRATE] Ratio: \(String(format: "%.4f", Double(topChanged) / Double(max(1, botChanged))))")

        let ratio = Double(topChanged) / Double(max(1, botChanged))
        #expect(abs(ratio - 1.0) < 0.1, "Modification rate bias: \(ratio)")
    }

    @Test("Small pop 150K (non-power-of-2) adjacent")
    func smallPop_nonPow2_adjacent() throws {
        let engine = try SoupEngine(pairingMode: .adjacent, maxSteps: 8192, populationOverride: 150_000)
        print("[BAND] pop=\(engine.config.population) interactions=\(engine.config.interactionsPerFrame) mode=adjacent maxSteps=8192")

        engine.populateL1FromCPU()
        reportBands("gen=0", bandAverages(engine: engine))

        for milestone in [500, 2000, 5000, 10000] {
            let prev = milestone == 500 ? 0 : [500, 2000, 5000, 10000][[500, 2000, 5000, 10000].firstIndex(of: milestone)! - 1]
            runSteps(engine: engine, count: milestone - prev)
            engine.populateL1FromCPU()
            reportBands("gen=\(milestone)", bandAverages(engine: engine))
        }

        let rows = rowAverages(engine: engine)
        let drift = checkMonotonicDrift(rows)
        print("[BAND] top-half avg=\(String(format: "%.6f", drift.top)) bottom-half avg=\(String(format: "%.6f", drift.bottom)) drift=\(String(format: "%.6f", drift.spread))")
        #expect(drift.spread < 0.01, "Top-vs-bottom drift: \(drift.spread) — banding detected")
    }
}
