import Foundation

public struct SoupConfig {
    public var population: Int
    public var tapeLength: Int
    public var stepsPerInteraction: Int
    public var interactionsPerFrame: Int

    public static let tapeDefault = 64
    public static let stepsDefault = 256

    public init(population: Int, tapeLength: Int, stepsPerInteraction: Int, interactionsPerFrame: Int) {
        self.population = population
        self.tapeLength = tapeLength
        self.stepsPerInteraction = stepsPerInteraction
        self.interactionsPerFrame = interactionsPerFrame
    }

    /// Max soup buffer size: 10 GB. ~160M programs at 64 bytes/tape.
    /// Safe on machines with 128GB+ unified memory.
    public static let maxSoupBytes = 10 * 1024 * 1024 * 1024  // 10 GB

    /// Compute max population that fits in the soup budget.
    public static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        let usable = min(bytes, maxSoupBytes)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame to fit in ~10ms GPU budget at 256 steps.
    /// Benchmarked on M4 Max: ~500K interactions×256 steps ≈ 5.7ms for 1M population.
    /// Scale linearly with population. Target: ~10ms per frame (leaving headroom for render + stats).
    public static func autoTuneInteractions(population: Int) -> Int {
        // ~500K interactions per 1M population hits ~6ms on M4 Max with 256 steps
        // For 16M pop, that's 500K interactions (not 8M) — population doesn't change compute cost per interaction
        let target = 500_000
        let maxFromPopulation = population / 2
        return min(target, maxFromPopulation)
    }
}
