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

public enum ExecutionMode: UInt32, CaseIterable, CustomStringConvertible {
    case competition = 0   // Normal BFF: A's program executes on B's tape
    case overwrite = 1     // No execution: A's tape copied directly onto B
    case dual = 2          // Dual pointers: both tapes execute in interleaved lockstep

    public var description: String {
        switch self {
        case .competition: return "competition"
        case .overwrite: return "overwrite"
        case .dual: return "dual"
        }
    }
}

public struct SoupConfig {
    public var population: Int
    public var tapeLength: Int
    public var stepsPerInteraction: Int
    public var interactionsPerFrame: Int
    public var pairingMode: PairingMode
    public var executionMode: ExecutionMode

    public static let tapeDefault = 64
    /// Paper uses 2^13 = 8192 steps per interaction.
    public static let stepsDefault = 8192

    public init(population: Int, tapeLength: Int, stepsPerInteraction: Int, interactionsPerFrame: Int, pairingMode: PairingMode = .geometric, executionMode: ExecutionMode = .competition) {
        self.population = population
        self.tapeLength = tapeLength
        self.stepsPerInteraction = stepsPerInteraction
        self.interactionsPerFrame = interactionsPerFrame
        self.pairingMode = pairingMode
        self.executionMode = executionMode
    }

    /// Max soup buffer size: 10 GB. ~160M programs at 64 bytes/tape.
    /// Safe on machines with 128GB+ unified memory.
    public static let maxSoupBytes = 10 * 1024 * 1024 * 1024  // 10 GB

    /// Compute max population that fits in the soup budget.
    public static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        let usable = min(bytes, maxSoupBytes)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame.
    /// Paper uses interactions = population (every program gets one interaction per gen).
    /// For large populations that's too expensive, so we cap at a GPU budget.
    public static func autoTuneInteractions(population: Int, maxSteps: Int) -> Int {
        // Paper-style: one interaction per program per generation
        let target = population
        // Hard cap: keep dispatch under ~10ms (allows many gens/frame at 30+ fps)
        let maxBudget = 1_000_000_000  // 1B step-evaluations ≈ 5-10ms on M4 Max
        let maxFromBudget = max(1, maxBudget / maxSteps)  // 122K at 8192 steps
        let maxFromPopulation = population / 2
        return min(target, min(maxFromBudget, maxFromPopulation))
    }
}
