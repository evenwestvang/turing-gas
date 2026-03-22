import Foundation

struct SoupConfig {
    var population: Int
    var tapeLength: Int
    var stepsPerInteraction: Int
    var interactionsPerFrame: Int

    static let tapeDefault = 64
    static let stepsDefault = 8192

    /// Compute max population that fits in `availableBytes`.
    static func maxPopulation(bytes: Int, tapeLength: Int = tapeDefault) -> Int {
        // Reserve 20% for overhead, seed buffer, summary buffers, etc.
        let usable = Int(Double(bytes) * 0.8)
        return usable / tapeLength
    }

    /// Auto-tune interactions per frame based on bandwidth budget.
    /// Budget: ~9 GB/frame at 60fps on M4 Max (546 GB/s).
    /// Each interaction: 256 bytes (read 128 + write 128).
    static func autoTuneInteractions(population: Int, bandwidthBudget: Int = 9 * 1024 * 1024 * 1024) -> Int {
        let maxFromBandwidth = bandwidthBudget / 256
        let maxFromPopulation = population / 2
        return min(maxFromBandwidth, maxFromPopulation)
    }
}
