import Testing
import Metal
@testable import BFF

@Suite("Instruction Distribution")
struct InstructionDistributionTests {

    @Test("Byte frequency after evolution")
    func byteFrequencyAfterEvolution() throws {
        let pop = 256
        let gens = 500
        let tapeLength = 64

        let engine = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .competition,
            tapeLength: tapeLength
        )

        // Run generations
        for _ in 0..<gens {
            let cb = engine.commandQueue.makeCommandBuffer()!
            engine.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // Count byte frequencies
        let totalBytes = pop * tapeLength
        let ptr = engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: totalBytes)

        var counts = [UInt8: Int]()
        for i in 0..<totalBytes {
            counts[ptr[i], default: 0] += 1
        }

        // BFF instruction names
        let bffInstructions: [(UInt8, String)] = [
            (43, "+"), (45, "-"), (60, "<"), (62, ">"),
            (123, "{"), (125, "}"), (46, "."), (44, ","),
            (91, "["), (93, "]")
        ]

        print("=== Byte frequency after \(gens) generations (competition mode, pop=\(pop)) ===")
        print("Total bytes: \(totalBytes)")

        var bffTotal = 0
        for (byte, name) in bffInstructions {
            let count = counts[byte] ?? 0
            bffTotal += count
            let pct = Double(count) / Double(totalBytes) * 100
            let expected = Double(totalBytes) / 256.0
            let ratio = Double(count) / expected
            print("  \(name) (\(byte)): \(count) (\(String(format: "%.2f", pct))%) ratio vs uniform: \(String(format: "%.2fx", ratio))")
        }

        let nonBff = totalBytes - bffTotal
        print("  non-BFF: \(nonBff) (\(String(format: "%.2f", Double(nonBff) / Double(totalBytes) * 100))%)")
        print("  BFF total: \(bffTotal) (\(String(format: "%.2f", Double(bffTotal) / Double(totalBytes) * 100))%)")

        // Also do dual mode
        let engine2 = try SoupEngine(
            pairingMode: .adjacent,
            maxSteps: 8192,
            populationOverride: pop,
            executionMode: .dual,
            tapeLength: tapeLength
        )

        for _ in 0..<gens {
            let cb = engine2.commandQueue.makeCommandBuffer()!
            engine2.step(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        let ptr2 = engine2.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: totalBytes)
        var counts2 = [UInt8: Int]()
        for i in 0..<totalBytes {
            counts2[ptr2[i], default: 0] += 1
        }

        print("\n=== Byte frequency after \(gens) generations (dual mode, pop=\(pop)) ===")
        var bffTotal2 = 0
        for (byte, name) in bffInstructions {
            let count = counts2[byte] ?? 0
            bffTotal2 += count
            let pct = Double(count) / Double(totalBytes) * 100
            let expected = Double(totalBytes) / 256.0
            let ratio = Double(count) / expected
            print("  \(name) (\(byte)): \(count) (\(String(format: "%.2f", pct))%) ratio vs uniform: \(String(format: "%.2fx", ratio))")
        }
        let nonBff2 = totalBytes - bffTotal2
        print("  non-BFF: \(nonBff2) (\(String(format: "%.2f", Double(nonBff2) / Double(totalBytes) * 100))%)")
        print("  BFF total: \(bffTotal2) (\(String(format: "%.2f", Double(bffTotal2) / Double(totalBytes) * 100))%)")
    }
}
