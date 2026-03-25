import SwiftUI

public struct MainContentView: View {
    let engine: SoupEngine

    public init(engine: SoupEngine) {
        self.engine = engine
    }

    public var body: some View {
        VStack(spacing: 0) {
            StatsBarView(
                totalPairings: engine.totalPairings,
                population: engine.config.population,
                entropy: engine.entropyTracker.globalEntropy,
                activity: engine.computationalActivity,
                maxSteps: engine.config.stepsPerInteraction,
                pairingsPerSec: engine.pairingsPerSecond
            )

            HStack(spacing: 0) {
                ZStack(alignment: .topLeading) {
                    SoupView(engine: engine)

                    // Breadcrumb overlay
                    Text(engine.zoomState.breadcrumbText)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.white.opacity(0.8))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(4)
                        .padding(8)
                        .allowsHitTesting(false)
                }

                SidebarView(engine: engine)
            }

            TapeInspectorView(
                tapeData: engine.selectedProgramIndex.flatMap { engine.readTapeData(programIndex: $0) },
                programIndex: engine.selectedProgramIndex
            )
        }
        .background(Color(red: 0.04, green: 0.04, blue: 0.04))
    }
}
