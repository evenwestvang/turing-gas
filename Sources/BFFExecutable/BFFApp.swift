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
                    engine = try SoupEngine()
                } catch {
                    self.error = error.localizedDescription
                }
            }
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1400, height: 900)
    }
}
