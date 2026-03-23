import SwiftUI

public struct TapeInspectorView: View {
    let tapeData: [UInt8]?
    let programIndex: Int?

    private static let bffCommands: Set<UInt8> = [43, 45, 60, 62, 123, 125, 46, 44, 91, 93]

    public init(tapeData: [UInt8]? = nil, programIndex: Int? = nil) {
        self.tapeData = tapeData
        self.programIndex = programIndex
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(programIndex.map { "TAPE #\($0)" } ?? "TAPE —")
                    .font(.system(size: 7, design: .monospaced))
                    .tracking(1)
                    .foregroundStyle(Color(white: 0.4))
                Spacer()
            }
            if let data = tapeData {
                HStack(spacing: 1) {
                    ForEach(Array(data.enumerated()), id: \.offset) { _, byte in
                        Rectangle()
                            .fill(byteColor(byte))
                            .frame(height: 14)
                            .border(Self.bffCommands.contains(byte) ? Color.green.opacity(0.5) : Color.clear, width: 1)
                    }
                }
            } else {
                Rectangle().fill(Color(white: 0.05)).frame(height: 14)
            }
        }
        .padding(6)
        .background(Color(white: 0.02))
        .border(Color(white: 0.13), width: 1)
    }

    private func byteColor(_ byte: UInt8) -> Color {
        let hue = Double(byte) / 256.0
        let brightness = Self.bffCommands.contains(byte) ? 0.6 : 0.15 + Double(byte) / 255.0 * 0.35
        return Color(hue: hue, saturation: Self.bffCommands.contains(byte) ? 0.7 : 0.3, brightness: brightness)
    }
}
