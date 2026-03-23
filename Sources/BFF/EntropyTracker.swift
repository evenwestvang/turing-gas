import Foundation
import Compression

@Observable
public final class EntropyTracker {
    public private(set) var globalEntropy: Double = 8.0
    public private(set) var compressionRatio: Double = 1.0
    public private(set) var entropyHistory: [Double] = []
    public private(set) var topPrograms: [(index: Int, entropy: Double, generation: UInt64)] = []
    public private(set) var instructionFrequencies: [UInt8: Int] = [:]

    private let sampleSize = 10_000
    private let topK = 50

    public static let bffCommands: Set<UInt8> = [43, 45, 60, 62, 123, 125, 46, 44, 91, 93]

    public init() {}

    public static func shannonEntropy(_ data: [UInt8]) -> Double {
        guard !data.isEmpty else { return 0.0 }
        var counts = [Int](repeating: 0, count: 256)
        for byte in data { counts[Int(byte)] += 1 }
        let total = Double(data.count)
        var entropy = 0.0
        for count in counts where count > 0 {
            let p = Double(count) / total
            entropy -= p * (log(p) / log(2.0))
        }
        return entropy
    }

    public static func bffInstructionFrequency(_ data: [UInt8]) -> [UInt8: Int] {
        var freq = [UInt8: Int]()
        for byte in data {
            if bffCommands.contains(byte) {
                freq[byte, default: 0] += 1
            }
        }
        return freq
    }

    public func update(soupPointer: UnsafePointer<UInt8>, population: Int, tapeLength: Int, generation: UInt64) {
        let count = min(sampleSize, population)
        var totalEntropy = 0.0
        var allFreqs = [UInt8: Int]()
        var sampleBytes = [UInt8]()
        var candidates: [(index: Int, entropy: Double)] = []

        for _ in 0..<count {
            let idx = Int.random(in: 0..<population)
            let offset = idx * tapeLength
            let tape = Array(UnsafeBufferPointer(start: soupPointer + offset, count: tapeLength))

            let e = Self.shannonEntropy(tape)
            totalEntropy += e
            candidates.append((idx, e))

            sampleBytes.append(contentsOf: tape)

            let freq = Self.bffInstructionFrequency(tape)
            for (k, v) in freq { allFreqs[k, default: 0] += v }
        }

        globalEntropy = totalEntropy / Double(count)
        instructionFrequencies = allFreqs

        let compressed = Self.compress(sampleBytes)
        compressionRatio = Double(compressed.count) / Double(sampleBytes.count)

        candidates.sort { $0.entropy < $1.entropy }
        let newTop = candidates.prefix(topK).map { (index: $0.index, entropy: $0.entropy, generation: generation) }
        var merged = topPrograms + newTop
        merged.sort { $0.entropy < $1.entropy }
        var seen = Set<Int>()
        topPrograms = merged.filter { seen.insert($0.index).inserted }.prefix(topK).map { $0 }

        entropyHistory.append(globalEntropy)
        if entropyHistory.count > 1000 { entropyHistory.removeFirst() }
    }

    private static func compress(_ data: [UInt8]) -> [UInt8] {
        // Random data can expand with zlib header; allocate extra space
        let bufferSize = data.count + data.count / 10 + 64
        var output = [UInt8](repeating: 0, count: bufferSize)
        let compressedSize = compression_encode_buffer(
            &output, bufferSize,
            data, data.count,
            nil,
            COMPRESSION_ZLIB
        )
        if compressedSize == 0 { return data }  // compression failed, treat as 1:1
        return Array(output.prefix(compressedSize))
    }
}
