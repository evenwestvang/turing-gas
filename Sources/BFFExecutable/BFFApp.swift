import SwiftUI
import BFF

@main
struct BFFApp: App {
    @State private var engine: SoupEngine? = nil
    @State private var error: String? = nil

    var body: some Scene {
        WindowGroup {
            Group {
                if let engine {
                    MainContentView(engine: engine)
                } else if let error {
                    Text("Error: \(error)")
                        .foregroundStyle(.red)
                } else {
                    Text("Initializing soup...")
                        .foregroundStyle(.white)
                }
            }
            .frame(minWidth: 1024, minHeight: 768)
            .navigationTitle(engine.map { "BFF Soup — \($0.config.population) programs" } ?? "BFF Soup")
            .background(Color(red: 0.04, green: 0.04, blue: 0.04))
            .task {
                do {
                    // --- Run configuration (change these to experiment) ---
                    let pairingMode: PairingMode = .adjacent
                    let maxSteps = SoupConfig.stepsDefault  // 8192 (paper default)
                    // let populationOverride: Int? = 131_072  // paper's 2^17

                    let e = try SoupEngine(
                        pairingMode: pairingMode,
                        maxSteps: maxSteps
                    )
                    print("BFF Soup initialized:")
                    print("  Population: \(e.config.population)")
                    print("  Tape length: \(e.config.tapeLength)")
                    print("  Steps/interaction: \(e.config.stepsPerInteraction)")
                    print("  Interactions/frame: \(e.config.interactionsPerFrame)")
                    print("  Pairing mode: \(e.config.pairingMode)")
                    print("  Soup buffer: \(e.config.population * e.config.tapeLength / (1024*1024)) MB")
                    engine = e
                } catch {
                    self.error = error.localizedDescription
                }
            }
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1400, height: 900)
    }
}
