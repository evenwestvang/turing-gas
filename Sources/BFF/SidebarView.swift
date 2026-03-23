import SwiftUI

public struct SidebarView: View {
    let entropyTracker: EntropyTracker
    let generation: UInt64

    public init(entropyTracker: EntropyTracker, generation: UInt64) {
        self.entropyTracker = entropyTracker
        self.generation = generation
    }

    public var body: some View {
        VStack(spacing: 2) {
            sidebarPanel("MAP") {
                Rectangle()
                    .fill(Color(white: 0.05))
                    .overlay(Text("Mini-map").font(.system(size: 9, design: .monospaced)).foregroundStyle(Color(white: 0.3)))
            }
            .frame(minHeight: 120)

            sidebarPanel("ENTROPY RANKING") {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(entropyTracker.topPrograms.prefix(10).enumerated()), id: \.offset) { _, entry in
                        HStack(spacing: 4) {
                            Text("#\(entry.index)")
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(Color(white: 0.6))
                            Spacer()
                            Text(String(format: "%.1f", entry.entropy))
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(entropyColor(entry.entropy))
                            let age = generation - entry.generation
                            if age > 100 {
                                Circle().fill(Color(white: 0.3)).frame(width: 4, height: 4)
                            }
                        }
                    }
                }
            }

            sidebarPanel("ENTROPY / GEN") {
                EntropyGraphView(history: entropyTracker.entropyHistory)
            }
            .frame(minHeight: 60)

            sidebarPanel("BFF INSTR FREQ") {
                InstructionFrequencyView(frequencies: entropyTracker.instructionFrequencies)
            }
            .frame(minHeight: 50)

            sidebarPanel("COMPRESSION") {
                HStack(spacing: 4) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle().fill(Color(white: 0.1))
                            Rectangle()
                                .fill(Color.orange)
                                .frame(width: geo.size.width * entropyTracker.compressionRatio)
                        }
                        .cornerRadius(2)
                    }
                    .frame(height: 6)
                    Text(String(format: "%.2f", entropyTracker.compressionRatio))
                        .font(.system(size: 9, design: .monospaced))
                        .fontWeight(.bold)
                        .foregroundStyle(.orange)
                }
            }
            .frame(height: 30)
        }
        .frame(width: 200)
    }

    private func sidebarPanel<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 7, design: .monospaced))
                .tracking(1)
                .foregroundStyle(Color(white: 0.4))
            content()
        }
        .padding(6)
        .background(Color(white: 0.02))
        .border(Color(white: 0.13), width: 1)
    }

    private func entropyColor(_ e: Double) -> Color {
        let t = min(max(e / 8.0, 0), 1)
        return Color(red: 1 - t, green: 0.1, blue: t)
    }
}

public struct EntropyGraphView: View {
    let history: [Double]

    public init(history: [Double]) {
        self.history = history
    }

    public var body: some View {
        GeometryReader { geo in
            if history.count > 1 {
                Path { path in
                    let w = geo.size.width
                    let h = geo.size.height
                    let count = history.count
                    for (i, val) in history.enumerated() {
                        let x = w * CGFloat(i) / CGFloat(count - 1)
                        let y = h * (1 - CGFloat(val / 8.0))
                        if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                        else { path.addLine(to: CGPoint(x: x, y: y)) }
                    }
                }
                .stroke(Color.green, lineWidth: 1)
            }
        }
    }
}

public struct InstructionFrequencyView: View {
    let frequencies: [UInt8: Int]
    private let commands: [(UInt8, String)] = [
        (43, "+"), (45, "-"), (60, "<"), (62, ">"),
        (123, "{"), (125, "}"), (46, "."), (44, ","),
        (91, "["), (93, "]")
    ]
    private let hues: [Double] = [0, 36, 72, 108, 144, 180, 216, 252, 288, 324]

    public init(frequencies: [UInt8: Int]) {
        self.frequencies = frequencies
    }

    public var body: some View {
        let maxVal = frequencies.values.max() ?? 1
        HStack(spacing: 2) {
            ForEach(Array(commands.enumerated()), id: \.offset) { i, cmd in
                VStack(spacing: 1) {
                    GeometryReader { geo in
                        let count = frequencies[cmd.0] ?? 0
                        let height = geo.size.height * CGFloat(count) / CGFloat(maxVal)
                        VStack {
                            Spacer()
                            Rectangle()
                                .fill(Color(hue: hues[i] / 360.0, saturation: 0.7, brightness: 0.8))
                                .frame(height: max(height, 1))
                                .cornerRadius(1)
                        }
                    }
                    Text(cmd.1)
                        .font(.system(size: 6, design: .monospaced))
                        .foregroundStyle(Color(white: 0.4))
                }
            }
        }
    }
}
