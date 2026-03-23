import SwiftUI

public struct MainContentView: View {
    let engine: SoupEngine

    public init(engine: SoupEngine) {
        self.engine = engine
    }

    public var body: some View {
        VStack(spacing: 0) {
            StatsBarView(
                generation: engine.generation,
                population: engine.config.population,
                entropy: engine.entropyTracker.globalEntropy,
                compressionRatio: engine.entropyTracker.compressionRatio
            )

            HStack(spacing: 0) {
                SoupView(engine: engine)
                SidebarView(
                    entropyTracker: engine.entropyTracker,
                    generation: engine.generation
                )
            }

            TapeInspectorView(tapeData: nil, programIndex: nil)
        }
        .background(Color(red: 0.04, green: 0.04, blue: 0.04))
    }
}
