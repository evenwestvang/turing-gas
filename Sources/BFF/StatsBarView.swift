import SwiftUI

public struct StatsBarView: View {
    let totalPairings: UInt64
    let population: Int
    let entropy: Double
    let activity: Double
    let maxSteps: Int
    let pairingsPerSec: Double

    public init(totalPairings: UInt64, population: Int, entropy: Double, activity: Double, maxSteps: Int, pairingsPerSec: Double) {
        self.totalPairings = totalPairings
        self.population = population
        self.entropy = entropy
        self.activity = activity
        self.maxSteps = maxSteps
        self.pairingsPerSec = pairingsPerSec
    }

    public var body: some View {
        HStack(spacing: 16) {
            Text("BFF SOUP")
                .font(.system(.caption, design: .monospaced))
                .fontWeight(.bold)
                .tracking(2)

            Spacer()

            statItem("PAIRINGS", formatLargeNumber(Int(min(totalPairings, UInt64(Int.max)))))
            statItem("PAIR/S", formatLargeNumber(Int(pairingsPerSec)))
            statItem("POP", formatLargeNumber(population))
            statItem("ENTROPY", String(format: "%.3f", entropy), color: entropy < 6.0 ? .green : .white)
            statItem("ACTIVITY", String(format: "%.0f / %d", activity, maxSteps), color: activity > Double(maxSteps) * 0.1 ? .green : .white)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black)
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color.black).frame(height: 2)
        }
    }

    private func statItem(_ label: String, _ value: String, color: Color = .white) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(Color(white: 0.4))
            Text(value)
                .font(.system(size: 11, design: .monospaced))
                .fontWeight(.medium)
                .foregroundStyle(color)
        }
    }

    private func formatLargeNumber(_ n: Int) -> String {
        if n >= 1_000_000_000 { return String(format: "%.1fB", Double(n) / 1e9) }
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1e6) }
        if n >= 1_000 { return String(format: "%.1fK", Double(n) / 1e3) }
        return "\(n)"
    }
}
