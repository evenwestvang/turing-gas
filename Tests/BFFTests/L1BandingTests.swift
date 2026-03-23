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
