import Testing
import Metal
import Foundation
@testable import BFF

@Suite("Performance")
struct PerformanceTests {

    @Test("Generations per second — competition mode")
    func competitionPerformance() throws {
        let pop = 1024
        let tapeLength = 64
        let maxSteps = 8192
        let generations = 50

        let engine = try SoupEngine(
            pairingMode: .geometric,
            maxSteps: maxSteps,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: tapeLength
        )

        // Warmup
        for _ in 0..<5 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<generations {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let genPerSec = Double(generations) / elapsed

        print("=== Competition Performance (pop=\(pop), tape=\(tapeLength), steps=\(maxSteps)) ===")
        print("  \(generations) generations in \(String(format: "%.3f", elapsed))s")
        print("  \(String(format: "%.1f", genPerSec)) gen/sec")
        print("  \(String(format: "%.2f", elapsed / Double(generations) * 1000))ms per generation")
        print("  interactions/gen: \(engine.config.interactionsPerFrame)")
    }

    @Test("Full-scale competition (131K population)")
    func fullScaleCompetition() throws {
        let pop = 131072
        let tapeLength = 64
        let maxSteps = 8192

        let engine = try SoupEngine(
            pairingMode: .geometric,
            maxSteps: maxSteps,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: tapeLength
        )

        // Warmup
        for _ in 0..<3 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // --- Serial benchmark (one commit per gen, like worst-case) ---
        let serialGens = 10
        let start1 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<serialGens {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        let elapsed1 = CFAbsoluteTimeGetCurrent() - start1

        // --- Batched benchmark (multiple gens per commit, like real app) ---
        let batchedGens = 50
        let gensPerBatch = 10
        let start2 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<(batchedGens / gensPerBatch) {
            let cb = engine.commandQueue.makeCommandBuffer()!
            for _ in 0..<gensPerBatch {
                engine.step(commandBuffer: cb)
            }
            cb.commit()
            cb.waitUntilCompleted()
        }
        let elapsed2 = CFAbsoluteTimeGetCurrent() - start2

        print("=== Full-Scale Competition (pop=\(pop), tape=\(tapeLength), steps=\(maxSteps)) ===")
        print("  interactions/gen: \(engine.config.interactionsPerFrame)")
        print("  Serial: \(String(format: "%.1f", Double(serialGens)/elapsed1)) gen/sec (\(String(format: "%.1f", elapsed1/Double(serialGens)*1000))ms/gen)")
        print("  Batched: \(String(format: "%.1f", Double(batchedGens)/elapsed2)) gen/sec (\(String(format: "%.1f", elapsed2/Double(batchedGens)*1000))ms/gen)")
    }

    @Test("Generations per second — dual mode")
    func dualPerformance() throws {
        let pop = 1024
        let tapeLength = 64
        let maxSteps = 8192
        let generations = 50

        let engine = try SoupEngine(
            pairingMode: .geometric,
            maxSteps: maxSteps,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: tapeLength
        )

        // Warmup
        for _ in 0..<5 {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<generations {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let genPerSec = Double(generations) / elapsed

        print("=== Dual Performance (pop=\(pop), tape=\(tapeLength), steps=\(maxSteps)) ===")
        print("  \(generations) generations in \(String(format: "%.3f", elapsed))s")
        print("  \(String(format: "%.1f", genPerSec)) gen/sec")
        print("  \(String(format: "%.2f", elapsed / Double(generations) * 1000))ms per generation")
        print("  interactions/gen: \(engine.config.interactionsPerFrame)")
    }
}
