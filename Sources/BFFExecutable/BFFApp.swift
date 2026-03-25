import SwiftUI
import AppKit
import BFF

@main
struct BFFApp: App {
    @State private var engine: SoupEngine? = nil
    @State private var error: String? = nil
    @State private var configured = false

    // Recording mode: --record <dir>
    private let isRecording: Bool
    private let recordDir: String?

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)

        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--record"), idx + 1 < args.count {
            isRecording = true
            recordDir = args[idx + 1]
        } else {
            isRecording = false
            recordDir = nil
        }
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
                    if isRecording {
                        // Auto-start in recording mode
                        Color.black.onAppear { startRecording() }
                    } else {
                        ConfigView { population, pairingMode, maxSteps, executionMode, tapeLength in
                            configured = true
                            startEngine(
                                population: population, pairingMode: pairingMode,
                                maxSteps: maxSteps, executionMode: executionMode,
                                tapeLength: tapeLength, recording: false
                            )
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
        .defaultSize(
            width: isRecording ? 2560 : 1400,
            height: isRecording ? 1440 : 900
        )
    }

    private func startRecording() {
        configured = true
        // Recording preset: 128-byte tapes, 16384 steps, dual/competition, geometric pairing
        startEngine(
            population: 131072,
            pairingMode: .geometric,
            maxSteps: 16384,
            executionMode: .dual,
            tapeLength: 128,
            recording: true
        )
    }

    private func startEngine(
        population: Int, pairingMode: PairingMode, maxSteps: Int,
        executionMode: ExecutionMode, tapeLength: Int, recording: Bool
    ) {
        do {
            let e = try SoupEngine(
                pairingMode: pairingMode,
                maxSteps: maxSteps,
                populationOverride: population,
                executionMode: executionMode,
                tapeLength: tapeLength
            )
            if recording, let dir = recordDir {
                try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
                e.recordingDir = dir
                print("Recording frames to: \(dir)")
            }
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
}
