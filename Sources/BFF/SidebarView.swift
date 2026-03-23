import SwiftUI

public struct SidebarView: View {
    let engine: SoupEngine

    public init(engine: SoupEngine) {
        self.engine = engine
    }

    public var body: some View {
        VStack(spacing: 2) {
            sidebarPanel("MAP") {
                MiniMapView(
                    image: engine.miniMapImage,
                    zoomState: engine.zoomState
                )
                .aspectRatio(1, contentMode: .fit)
            }
            .frame(minHeight: 120)

            sidebarPanel("ENTROPY RANKING") {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(engine.entropyTracker.topPrograms.prefix(10).enumerated()), id: \.offset) { _, entry in
                        let isSelected = engine.selectedProgramIndex == entry.index
                        HStack(spacing: 4) {
                            Text("#\(entry.index)")
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(isSelected ? Color.white : Color(white: 0.6))
                            Spacer()
                            Text(String(format: "%.1f", entry.entropy))
                                .font(.system(size: 8, design: .monospaced))
                                .foregroundStyle(entropyColor(entry.entropy))
                            let age = engine.generation - entry.generation
                            if age > 100 {
                                Circle().fill(Color(white: 0.3)).frame(width: 4, height: 4)
                            }
                        }
                        .padding(.horizontal, 4)
                        .padding(.vertical, 2)
                        .background(isSelected ? Color.white.opacity(0.1) : Color.clear)
                        .cornerRadius(2)
                        .contentShape(Rectangle())
                        .onTapGesture {
                            engine.zoomState.programNavigateRequest = entry.index
                        }
                    }
                }
            }

            sidebarPanel("ENTROPY / GEN") {
                EntropyGraphView(history: engine.entropyTracker.entropyHistory, maxValue: 8.0, color: .green)
            }
            .frame(minHeight: 50)

            sidebarPanel("ACTIVITY / GEN") {
                EntropyGraphView(history: engine.activityHistory, maxValue: 100.0, color: .orange)
            }
            .frame(minHeight: 50)

            sidebarPanel("BFF INSTR FREQ") {
                InstructionFrequencyView(frequencies: engine.entropyTracker.instructionFrequencies)
            }
            .frame(minHeight: 50)

            sidebarPanel("COMPRESSION") {
                HStack(spacing: 4) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle().fill(Color(white: 0.1))
                            Rectangle()
                                .fill(Color.orange)
                                .frame(width: geo.size.width * engine.entropyTracker.compressionRatio)
                        }
                        .cornerRadius(2)
                    }
                    .frame(height: 6)
                    Text(String(format: "%.2f", engine.entropyTracker.compressionRatio))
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
        let s = 1.0 - t  // bright for low entropy
        return Color(red: s * s * 0.6 + s * 0.4, green: s * s * s * 0.5 + s * s * 0.3, blue: s * s * s * s * 0.3)
    }
}

public struct MiniMapView: View {
    let image: CGImage?
    let zoomState: ZoomState

    public init(image: CGImage?, zoomState: ZoomState) {
        self.image = image
        self.zoomState = zoomState
    }

    public var body: some View {
        GeometryReader { geo in
            let size = geo.size
            ZStack {
                if let image {
                    Image(decorative: image, scale: 1.0)
                        .resizable()
                        .interpolation(.none)
                } else {
                    Rectangle()
                        .fill(Color(white: 0.05))
                        .overlay(
                            Text("Waiting for data...")
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(Color(white: 0.3))
                        )
                }

                // Viewport rectangle overlay
                if zoomState.gridWidth > 0 {
                    let gw = CGFloat(zoomState.gridWidth)
                    let viewScale = computeViewScale()
                    let normX = CGFloat(zoomState.panOffset.x) / gw
                    let normY = CGFloat(zoomState.panOffset.y) / gw
                    let normW = CGFloat(viewScale) / gw
                    let normH = CGFloat(viewScale) / gw

                    Rectangle()
                        .stroke(Color.white, lineWidth: 1)
                        .frame(
                            width: max(normW * size.width, 2),
                            height: max(normH * size.height, 2)
                        )
                        .position(
                            x: (normX + normW * 0.5) * size.width,
                            y: (normY + normH * 0.5) * size.height
                        )
                }
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onEnded { value in
                        let clickX = Float(value.location.x / size.width)
                        let clickY = Float(value.location.y / size.height)
                        let gw = Float(zoomState.gridWidth)
                        let targetX = clickX * gw
                        let targetY = clickY * gw
                        zoomState.navigateRequest = SIMD2<Float>(targetX, targetY)
                    }
            )
        }
    }

    private func computeViewScale() -> CGFloat {
        let gw = CGFloat(zoomState.gridWidth)
        guard gw > 0 else { return 1 }
        return gw * pow(1.0 / gw, CGFloat(zoomState.zoomLevel) / 4.0)
    }
}

public struct EntropyGraphView: View {
    let history: [Double]
    let maxValue: Double
    let color: Color

    public init(history: [Double], maxValue: Double = 8.0, color: Color = .green) {
        self.history = history
        self.maxValue = maxValue
        self.color = color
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
                        let y = h * (1 - CGFloat(min(val / maxValue, 1.0)))
                        if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                        else { path.addLine(to: CGPoint(x: x, y: y)) }
                    }
                }
                .stroke(color, lineWidth: 1)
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
