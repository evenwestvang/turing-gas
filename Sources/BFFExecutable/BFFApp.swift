import SwiftUI
import AppKit
import BFF

@main
struct BFFApp: App {
    @State private var engine: SoupEngine? = nil
    @State private var error: String? = nil
    @State private var configured = false

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup {
            Group {
                if let engine {
                    MainContentView(engine: engine)
                } else if let error {
                    Text("Error: \(error)")
                        .foregroundStyle(.red)
                } else if !configured {
                    ConfigView { population, pairingMode, maxSteps, executionMode, tapeLength in
                        configured = true
                        do {
                            let e = try SoupEngine(
                                pairingMode: pairingMode,
                                maxSteps: maxSteps,
                                populationOverride: population,
                                executionMode: executionMode,
                                tapeLength: tapeLength
                            )
                            print("BFF Soup initialized:")
                            print("  Population: \(e.config.population)")
                            print("  Tape length: \(e.config.tapeLength)")
                            print("  Steps/interaction: \(e.config.stepsPerInteraction)")
                            print("  Interactions/frame: \(e.config.interactionsPerFrame)")
                            print("  Pairing mode: \(e.config.pairingMode)")
                            print("  Execution mode: \(e.config.executionMode)")
                            print("  Soup buffer: \(e.config.population * e.config.tapeLength / (1024*1024)) MB")
                            engine = e
                        } catch {
                            self.error = error.localizedDescription
                        }
                    }
                } else {
                    Text("Initializing soup...")
                        .foregroundStyle(.white)
                }
            }
            .frame(minWidth: 1024, minHeight: 768)
            .navigationTitle(engine.map { "BFF Soup — \($0.config.population) programs" } ?? "BFF Soup")
            .background(Color.black)
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1400, height: 900)
    }
}
