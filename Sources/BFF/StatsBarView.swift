import SwiftUI

public struct StatsBarView: View {
    let generation: UInt64
    let population: Int
    let entropy: Double
    let activity: Double
    let maxSteps: Int
    let frameTimeMs: Double

    public init(generation: UInt64, population: Int, entropy: Double, activity: Double, maxSteps: Int, frameTimeMs: Double) {
        self.generation = generation
        self.population = population
        self.entropy = entropy
        self.activity = activity
        self.maxSteps = maxSteps
        self.frameTimeMs = frameTimeMs
    }

    public var body: some View {
        HStack(spacing: 16) {
            Text("BFF SOUP")
                .font(.system(.caption, design: .monospaced))
                .fontWeight(.bold)
                .tracking(2)

            Spacer()

            statItem("GEN", "\(generation)")
            statItem("POP", formatLargeNumber(population))
            statItem("ENTROPY", String(format: "%.3f", entropy), color: entropy < 6.0 ? .green : .white)
            let actPct = maxSteps > 0 ? activity / Double(maxSteps) * 100.0 : 0
            statItem("ACTIVITY", String(format: "%.1f%%", actPct), color: actPct > 10.0 ? .green : .white)
            let fps = frameTimeMs > 0 ? 1000.0 / frameTimeMs : 0
            statItem("FPS", String(format: "%.0f", fps), color: fps >= 50 ? .white : .red)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black)
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color(red: 0.88, green: 0, blue: 0)).frame(height: 2)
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
