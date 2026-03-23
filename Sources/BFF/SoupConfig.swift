import Foundation

public struct SoupConfig {
    public var population: Int
    public var tapeLength: Int
    public var stepsPerInteraction: Int
    public var interactionsPerFrame: Int

    public static let tapeDefault = 64
    public static let stepsDefault = 8192

    public init(population: Int, tapeLength: Int, stepsPerInteraction: Int, interactionsPerFrame: Int) {
        self.population = population
        self.tapeLength = tapeLength
        self.stepsPerInteraction = stepsPerInteraction
        self.interactionsPerFrame = interactionsPerFrame
    }

    /// Max soup buffer size: 1 GB default. Keeps allocation safe and startup fast.
    public static let maxSoupBytes = 1 * 1024 * 1024 * 1024  // 1 GB

    /// Compute max population that fits in the soup budget.
    public static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        let usable = min(bytes, maxSoupBytes)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame based on bandwidth budget.
    /// Budget: ~9 GB/frame at 60fps on M4 Max (546 GB/s).
    /// Each interaction: 256 bytes (read 128 + write 128).
    public static func autoTuneInteractions(population: Int, bandwidthBudget: Int = 9 * 1024 * 1024 * 1024) -> Int {
        let maxFromBandwidth = bandwidthBudget / 256
        let maxFromPopulation = population / 2
        return min(maxFromBandwidth, maxFromPopulation)
    }
}
