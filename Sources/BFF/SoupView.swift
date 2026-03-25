import SwiftUI
import MetalKit
import AppKit

public class InteractiveMTKView: MTKView {
    var onScroll: ((CGFloat, CGPoint) -> Void)?
    var onDrag: ((CGFloat, CGFloat) -> Void)?

    override public var acceptsFirstResponder: Bool { true }

    override public func scrollWheel(with event: NSEvent) {
        let loc = convert(event.locationInWindow, from: nil)
        onScroll?(event.scrollingDeltaY, loc)
    }

    override public func mouseDragged(with event: NSEvent) {
        onDrag?(event.deltaX, event.deltaY)
    }
}

public struct SoupView: NSViewRepresentable {
    public let engine: SoupEngine

    public init(engine: SoupEngine) {
        self.engine = engine
    }

    public func makeNSView(context: Context) -> InteractiveMTKView {
        let mtkView = InteractiveMTKView()
        mtkView.device = engine.device
        mtkView.layer?.isOpaque = true

        do {
            let renderer = try SoupRenderer(engine: engine, mtkView: mtkView)
            renderer.recordingDir = engine.recordingDir
            context.coordinator.renderer = renderer

            mtkView.onScroll = { [weak renderer, weak mtkView] deltaY, point in
                guard let renderer, let mtkView else { return }
                let zoomDelta = Float(deltaY) * 0.02
                renderer.zoom(by: zoomDelta, at: point, viewSize: mtkView.bounds.size)
            }

            mtkView.onDrag = { [weak renderer, weak mtkView] deltaX, deltaY in
                guard let renderer, let mtkView else { return }
                renderer.pan(by: deltaX, deltaY: deltaY, viewSize: mtkView.bounds.size)
            }
        } catch {
            print("Failed to create renderer: \(error)")
        }

        return mtkView
    }

    public func updateNSView(_ nsView: InteractiveMTKView, context: Context) {}

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public class Coordinator {
        var renderer: SoupRenderer?
    }
}
