import Testing
import Metal
@testable import BFF

@Suite("Determinism")
struct DeterminismTests {

    /// Fill a buffer with deterministic random BFF instructions using a simple LCG.
    private static let bffOpcodes: [UInt8] = [43, 44, 45, 46, 60, 62, 91, 93, 123, 125]
    private func fillDeterministic(_ buffer: MTLBuffer, seed: UInt32) {
        let ptr = buffer.contents().bindMemory(to: UInt8.self, capacity: buffer.length)
        var s = seed
        for i in 0..<buffer.length {
            s = s &* 1664525 &+ 1013904223  // Numerical Recipes LCG
            ptr[i] = Self.bffOpcodes[Int((s >> 16) % 10)]
        }
    }

    /// Compute a simple hash of a buffer's contents for comparison.
    private func bufferHash(_ buffer: MTLBuffer) -> UInt64 {
        let ptr = buffer.contents().bindMemory(to: UInt8.self, capacity: buffer.length)
        var hash: UInt64 = 14695981039346656037  // FNV-1a offset basis
        for i in 0..<buffer.length {
            hash ^= UInt64(ptr[i])
            hash = hash &* 1099511628211  // FNV-1a prime
        }
        return hash
    }

    /// Run N generations on an engine, waiting for completion after each.
    private func runGenerations(_ engine: SoupEngine, count: Int) {
        for _ in 0..<count {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
    }

    @Test("Competition mode: deterministic output for fixed input")
    func competitionDeterminism() throws {
        // Two identical engines, same initial state → must produce identical results
        let pop = 64
        let gens = 100

        let engine1 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: 64
        )
        let engine2 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: 64
        )

        // Overwrite both with identical deterministic data
        fillDeterministic(engine1.soupBuffer, seed: 42)
        fillDeterministic(engine1.seedBuffer, seed: 7)
        fillDeterministic(engine2.soupBuffer, seed: 42)
        fillDeterministic(engine2.seedBuffer, seed: 7)

        // Verify starting state matches
        let startHash1 = bufferHash(engine1.soupBuffer)
        let startHash2 = bufferHash(engine2.soupBuffer)
        #expect(startHash1 == startHash2, "Starting states don't match")

        runGenerations(engine1, count: gens)
        runGenerations(engine2, count: gens)

        let endHash1 = bufferHash(engine1.soupBuffer)
        let endHash2 = bufferHash(engine2.soupBuffer)
        #expect(endHash1 == endHash2, "Competition mode not deterministic: \(endHash1) vs \(endHash2)")

        // Verify soup actually changed
        #expect(endHash1 != startHash1, "Soup unchanged after \(gens) generations")

        // Hard-coded gold standard — if this changes, the BFF logic changed
        #expect(endHash1 == 6440669023279758057, "Competition gold standard changed: \(endHash1)")
    }

    @Test("Dual mode: deterministic output for fixed input")
    func dualDeterminism() throws {
        let pop = 64
        let gens = 100

        let engine1 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: 64
        )
        let engine2 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: 64
        )

        fillDeterministic(engine1.soupBuffer, seed: 42)
        fillDeterministic(engine1.seedBuffer, seed: 7)
        fillDeterministic(engine2.soupBuffer, seed: 42)
        fillDeterministic(engine2.seedBuffer, seed: 7)

        let startHash1 = bufferHash(engine1.soupBuffer)
        let startHash2 = bufferHash(engine2.soupBuffer)
        #expect(startHash1 == startHash2)

        runGenerations(engine1, count: gens)
        runGenerations(engine2, count: gens)

        let endHash1 = bufferHash(engine1.soupBuffer)
        let endHash2 = bufferHash(engine2.soupBuffer)
        #expect(endHash1 == endHash2, "Dual mode not deterministic: \(endHash1) vs \(endHash2)")
        #expect(endHash1 != startHash1, "Soup unchanged after \(gens) generations")

        #expect(endHash1 == 11617776829613302289, "Dual gold standard changed: \(endHash1)")
    }

    @Test("Competition and dual produce different results")
    func modesProduceDifferentResults() throws {
        let pop = 64
        let gens = 100

        let comp = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: 64
        )
        let dual = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: 64
        )

        // Same initial state
        fillDeterministic(comp.soupBuffer, seed: 42)
        fillDeterministic(comp.seedBuffer, seed: 7)
        fillDeterministic(dual.soupBuffer, seed: 42)
        fillDeterministic(dual.seedBuffer, seed: 7)

        runGenerations(comp, count: gens)
        runGenerations(dual, count: gens)

        let compHash = bufferHash(comp.soupBuffer)
        let dualHash = bufferHash(dual.soupBuffer)
        #expect(compHash != dualHash, "Competition and dual produced identical results — dual mode may not be active")

    }

    @Test("128-byte tapes: deterministic dual mode")
    func dualDeterminism128() throws {
        let pop = 64
        let gens = 100

        let engine1 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: 128
        )
        let engine2 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: 128
        )

        fillDeterministic(engine1.soupBuffer, seed: 42)
        fillDeterministic(engine1.seedBuffer, seed: 7)
        fillDeterministic(engine2.soupBuffer, seed: 42)
        fillDeterministic(engine2.seedBuffer, seed: 7)

        runGenerations(engine1, count: gens)
        runGenerations(engine2, count: gens)

        let endHash1 = bufferHash(engine1.soupBuffer)
        let endHash2 = bufferHash(engine2.soupBuffer)
        #expect(endHash1 == endHash2, "128-byte dual not deterministic: \(endHash1) vs \(endHash2)")

        #expect(endHash1 == 16594736591418968805, "Dual 128B gold standard changed: \(endHash1)")
    }
}
