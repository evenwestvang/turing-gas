import Foundation
import Metal
import MetalKit

final class SoupRenderer: NSObject, MTKViewDelegate {
    let engine: SoupEngine
    let renderPipeline: MTLRenderPipelineState
    private var visualParams: VisualParams
    private var frameCount: UInt64 = 0

    // Zoom/pan state
    var zoomLevel: Float = 0.0       // 0.0 = L1 overview, 4.0 = max zoom (single program)
    var panOffset: SIMD2<Float> = .zero  // offset in program-grid-space coordinates

    init(engine: SoupEngine, mtkView: MTKView) throws {
        self.engine = engine

        let library = try SoupEngine.compileShader(device: engine.device, resourceName: "SoupVisual")

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "soup_vertex")
        desc.fragmentFunction = library.makeFunction(name: "soup_fragment")
        desc.colorAttachments[0].pixelFormat = mtkView.colorPixelFormat

        self.renderPipeline = try engine.device.makeRenderPipelineState(descriptor: desc)

        let pop = engine.config.population
        let gridWidth = UInt32(ceil(sqrt(Double(pop))))
        let gridHeight = UInt32((pop + Int(gridWidth) - 1) / Int(gridWidth))

        self.visualParams = VisualParams(
            population: UInt32(pop),
            tapeLength: UInt32(engine.config.tapeLength),
            gridWidth: gridWidth,
            gridHeight: gridHeight,
            viewOffset: SIMD2<Float>(0, 0),
            viewScale: Float(gridWidth),
            zoomLevel: 0.0,
            l1GridWidth: 256,
            l2GridWidth: 1024
        )

        super.init()
        mtkView.delegate = self
        mtkView.device = engine.device
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.04, alpha: 1.0)
    }

    /// Computes the viewScale from the current zoomLevel.
    /// At zoom 0.0: viewScale = gridWidth (show everything).
    /// At zoom 4.0: viewScale = 1.0 (one program fills viewport width).
    private func computeViewScale() -> Float {
        let gw = Float(visualParams.gridWidth)
        return gw * pow(1.0 / gw, zoomLevel / 4.0)
    }

    /// Zoom towards a specific screen point. delta > 0 = zoom in, delta < 0 = zoom out.
    func zoom(by delta: Float, at screenPoint: CGPoint, viewSize: CGSize) {
        let oldScale = computeViewScale()

        // Screen-space normalized [0,1]
        let sx = Float(screenPoint.x / viewSize.width)
        let sy = Float(1.0 - screenPoint.y / viewSize.height) // flip Y for Metal UV convention

        // World position under cursor before zoom
        let worldX = panOffset.x + sx * oldScale
        let worldY = panOffset.y + sy * oldScale

        // Apply zoom delta
        zoomLevel = max(0.0, min(4.0, zoomLevel + delta))

        let newScale = computeViewScale()

        // Adjust pan so the world point under cursor stays put
        panOffset.x = worldX - sx * newScale
        panOffset.y = worldY - sy * newScale

        clampPan()
        updateZoomState()
    }

    /// Pan by screen-space delta (in points).
    func pan(by deltaX: CGFloat, deltaY: CGFloat, viewSize: CGSize) {
        let scale = computeViewScale()
        // Convert screen pixels to grid-space units
        panOffset.x -= Float(deltaX / viewSize.width) * scale
        panOffset.y += Float(deltaY / viewSize.height) * scale  // flip Y

        clampPan()
        updateZoomState()
    }

    private func clampPan() {
        let scale = computeViewScale()
        let maxX = Float(visualParams.gridWidth) - scale
        let maxY = Float(visualParams.gridHeight) - scale
        panOffset.x = max(0, min(panOffset.x, maxX))
        panOffset.y = max(0, min(panOffset.y, maxY))
    }

    private func updateZoomState() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.engine.zoomState.zoomLevel = self.zoomLevel
            self.engine.zoomState.panOffset = self.panOffset
            self.engine.zoomState.gridWidth = self.visualParams.gridWidth
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        // Handle program navigate requests (from sidebar entropy ranking)
        if let programIndex = engine.zoomState.programNavigateRequest {
            let gw = Int(visualParams.gridWidth)
            let col = programIndex % gw
            let row = programIndex / gw
            zoomLevel = 3.5
            let scale = computeViewScale()
            panOffset.x = Float(col) - scale * 0.5
            panOffset.y = Float(row) - scale * 0.5
            clampPan()
            updateZoomState()
            DispatchQueue.main.async { [weak self] in
                self?.engine.zoomState.programNavigateRequest = nil
                self?.engine.selectedProgramIndex = programIndex
            }
        }

        // Handle mini-map navigate requests
        if let nav = engine.zoomState.navigateRequest {
            let scale = computeViewScale()
            panOffset.x = nav.x - scale * 0.5
            panOffset.y = nav.y - scale * 0.5
            clampPan()
            updateZoomState()
            DispatchQueue.main.async { [weak self] in
                self?.engine.zoomState.navigateRequest = nil
            }
        }

        guard let drawable = view.currentDrawable,
              let passDescriptor = view.currentRenderPassDescriptor,
              let commandBuffer = engine.commandQueue.makeCommandBuffer() else {
            return
        }

        // Decide if we should compute stats this frame
        let shouldComputeStats = frameCount == 0 || frameCount % 60 == 0

        // Stats pass BEFORE step so we see the current state (including initial random soup)
        if shouldComputeStats {
            engine.dispatchStats(commandBuffer: commandBuffer)
        }

        // Compute pass — BFF simulation step
        engine.step(commandBuffer: commandBuffer)

        // Update visual params with current zoom/pan
        visualParams.viewOffset = panOffset
        visualParams.viewScale = computeViewScale()
        visualParams.zoomLevel = zoomLevel

        // Render pass
        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            return
        }
        renderEncoder.setRenderPipelineState(renderPipeline)
        renderEncoder.setFragmentBuffer(engine.soupBuffer, offset: 0, index: 0)

        var params = visualParams
        renderEncoder.setFragmentBytes(&params, length: MemoryLayout<VisualParams>.stride, index: 1)

        renderEncoder.setFragmentBuffer(engine.l1SummaryBuffer, offset: 0, index: 2)
        renderEncoder.setFragmentBuffer(engine.l2SummaryBuffer, offset: 0, index: 3)

        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        renderEncoder.endEncoding()

        commandBuffer.present(drawable)

        let computeStats = shouldComputeStats
        commandBuffer.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            if computeStats {
                let ptr = self.engine.soupBuffer.contents().bindMemory(
                    to: UInt8.self,
                    capacity: self.engine.config.population * self.engine.config.tapeLength
                )
                self.engine.entropyTracker.update(
                    soupPointer: ptr,
                    population: self.engine.config.population,
                    tapeLength: self.engine.config.tapeLength,
                    generation: self.engine.generation
                )

                // Copy L1 summary for SwiftUI mini-map
                let l1Count = 256 * 256
                let l1Ptr = self.engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
                let l1Data = Array(UnsafeBufferPointer(start: l1Ptr, count: l1Count))
                DispatchQueue.main.async {
                    self.engine.l1SummaryData = l1Data
                }
            }
        }
        commandBuffer.commit()
        frameCount += 1
    }
}

struct VisualParams {
    var population: UInt32
    var tapeLength: UInt32
    var gridWidth: UInt32
    var gridHeight: UInt32
    var viewOffset: SIMD2<Float>
    var viewScale: Float
    var zoomLevel: Float
    var l1GridWidth: UInt32
    var l2GridWidth: UInt32
}
