import Foundation

public enum PairingMode: UInt32, CaseIterable, CustomStringConvertible {
    case random = 0      // Uniform random from entire population (no locality)
    case adjacent = 1    // Uniform random from 3x3 Moore neighborhood
    case geometric = 2   // Geometric distance via ctz(): ~50% ±1, ~25% ±2, ~12.5% ±4, ...

    public var description: String {
        switch self {
        case .random: return "random"
        case .adjacent: return "adjacent"
        case .geometric: return "geometric"
        }
    }
}

public struct SoupConfig {
    public var population: Int
    public var tapeLength: Int
    public var stepsPerInteraction: Int
    public var interactionsPerFrame: Int
    public var pairingMode: PairingMode

    public static let tapeDefault = 64
    /// Paper uses 2^13 = 8192 steps per interaction.
    public static let stepsDefault = 8192

    public init(population: Int, tapeLength: Int, stepsPerInteraction: Int, interactionsPerFrame: Int, pairingMode: PairingMode = .geometric) {
        self.population = population
        self.tapeLength = tapeLength
        self.stepsPerInteraction = stepsPerInteraction
        self.interactionsPerFrame = interactionsPerFrame
        self.pairingMode = pairingMode
    }

    /// Max soup buffer size: 10 GB. ~160M programs at 64 bytes/tape.
    /// Safe on machines with 128GB+ unified memory.
    public static let maxSoupBytes = 10 * 1024 * 1024 * 1024  // 10 GB

    /// Compute max population that fits in the soup budget.
    public static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        let usable = min(bytes, maxSoupBytes)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame to keep GPU budget constant (~128M step-evaluations).
    /// Benchmarked on M4 Max: 500K interactions × 256 steps ≈ 5.7ms.
    /// Budget scales inversely with maxSteps so total work stays the same.
    public static func autoTuneInteractions(population: Int, maxSteps: Int) -> Int {
        let budget = 128_000_000  // ~6ms on M4 Max
        let target = max(1, budget / maxSteps)
        let maxFromPopulation = population / 2
        return min(target, maxFromPopulation)
    }
}
