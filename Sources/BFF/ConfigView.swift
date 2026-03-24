import SwiftUI

public struct ConfigView: View {
    @State private var populationText: String = "131072"
    @State private var maxStepsText: String = "8192"
    @State private var tapeLengthText: String = "64"
    @State private var selectedPairing: PairingMode = .adjacent
    @State private var selectedExecution: ExecutionMode = .competition

    let onStart: (Int, PairingMode, Int, ExecutionMode, Int) -> Void

    public init(onStart: @escaping (Int, PairingMode, Int, ExecutionMode, Int) -> Void) {
        self.onStart = onStart
    }

    public var body: some View {
        VStack(spacing: 0) {
            Text("BFF SOUP")
                .font(.system(size: 28, weight: .bold, design: .monospaced))
                .tracking(6)
                .foregroundColor(.white)
                .padding(.top, 40)

            Text("Primordial Soup Simulator")
                .font(.system(size: 13, design: .monospaced))
                .foregroundColor(Color(white: 0.4))
                .padding(.top, 4)

            VStack(alignment: .leading, spacing: 16) {
                configRow("POPULATION", $populationText, hint: "2^17=131072 (paper default)")
                configRow("MAX STEPS", $maxStepsText, hint: "2^13=8192 (paper default)")
                configRow("TAPE LENGTH", $tapeLengthText, hint: "64 (paper), 128/256 for dual")

                modeSelector("PAIRING MODE", PairingMode.allCases, selected: $selectedPairing)
                modeSelector("EXECUTION MODE", ExecutionMode.allCases, selected: $selectedExecution)
            }
            .padding(.top, 32)
            .frame(width: 400)

            Button(action: start) {
                Text("START")
                    .font(.system(size: 14, weight: .bold, design: .monospaced))
                    .tracking(4)
                    .foregroundColor(.white)
                    .padding(.horizontal, 40)
                    .padding(.vertical, 10)
                    .background(Color(red: 0.88, green: 0, blue: 0))
                    .cornerRadius(4)
            }
            .buttonStyle(.plain)
            .keyboardShortcut(.return, modifiers: [])
            .padding(.top, 32)

            Text("Press Enter to start")
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(Color(white: 0.3))
                .padding(.top, 8)

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black)
    }

    private func configRow(_ label: String, _ text: Binding<String>, hint: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(Color(white: 0.4))
            HStack {
                TextField("", text: text)
                    .font(.system(size: 14, design: .monospaced))
                    .textFieldStyle(.plain)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                    .background(Color(white: 0.1))
                    .cornerRadius(4)
                    .foregroundColor(.white)
                    .frame(width: 160)
                Text(hint)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(Color(white: 0.3))
            }
        }
    }

    private func modeSelector<T: RawRepresentable & CaseIterable & CustomStringConvertible>(
        _ label: String,
        _ cases: T.AllCases,
        selected: Binding<T>
    ) -> some View where T.RawValue == UInt32 {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(Color(white: 0.4))
            HStack(spacing: 8) {
                ForEach(Array(cases), id: \.rawValue) { mode in
                    Button(action: { selected.wrappedValue = mode }) {
                        Text(mode.description)
                            .font(.system(size: 12, design: .monospaced))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(selected.wrappedValue.rawValue == mode.rawValue ? Color(red: 0.88, green: 0, blue: 0) : Color(white: 0.15))
                            .foregroundColor(.white)
                            .cornerRadius(4)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func start() {
        let pop = Int(populationText) ?? 131_072
        let steps = Int(maxStepsText) ?? 8192
        let tape = Int(tapeLengthText) ?? 64
        onStart(pop, selectedPairing, steps, selectedExecution, tape)
    }
}
