import SwiftUI
import MetalKit

public struct SoupView: NSViewRepresentable {
    public let engine: SoupEngine

    public init(engine: SoupEngine) {
        self.engine = engine
    }

    public func makeNSView(context: Context) -> MTKView {
        let mtkView = MTKView()
        mtkView.device = engine.device
        mtkView.layer?.isOpaque = true

        do {
            let renderer = try SoupRenderer(engine: engine, mtkView: mtkView)
            context.coordinator.renderer = renderer
        } catch {
            print("Failed to create renderer: \(error)")
        }

        return mtkView
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {}

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public class Coordinator {
        var renderer: SoupRenderer?
    }
}
