import Foundation
import Metal
import MetalKit

final class SoupRenderer: NSObject, MTKViewDelegate {
    let engine: SoupEngine
    let renderPipeline: MTLRenderPipelineState
    private var visualParams: VisualParams
    private var frameCount: UInt64 = 0
    private var statsInFlight = false

    // Zoom/pan state
    var zoomLevel: Float = 0.0
    var panOffset: SIMD2<Float> = .zero

    init(engine: SoupEngine, mtkView: MTKView) throws {
        self.engine = engine

        let library = try SoupEngine.compileShader(device: engine.device, resourceName: "SoupVisual")

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "soup_vertex")
        desc.fragmentFunction = library.makeFunction(name: "soup_fragment")
        desc.colorAttachments[0].pixelFormat = mtkView.colorPixelFormat

        self.renderPipeline = try engine.device.makeRenderPipelineState(descriptor: desc)

        let pop = engine.config.population
        let gridWidth = UInt32(engine.gridWidth)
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
            screenWidth: 1024
        )

        super.init()

        // Populate L1 before first frame so overview heatmap is ready immediately
        engine.populateL1FromCPU()

        mtkView.delegate = self
        mtkView.device = engine.device
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.04, alpha: 1.0)
    }

    private func computeViewScale() -> Float {
        let gw = Float(visualParams.gridWidth)
        return gw * pow(1.0 / gw, zoomLevel / 4.0)
    }

    func zoom(by delta: Float, at screenPoint: CGPoint, viewSize: CGSize) {
        let oldScale = computeViewScale()
        let sx = Float(screenPoint.x / viewSize.width)
        let sy = Float(1.0 - screenPoint.y / viewSize.height)
        let worldX = panOffset.x + sx * oldScale
        let worldY = panOffset.y + sy * oldScale

        zoomLevel = max(0.0, min(4.0, zoomLevel + delta))
        let newScale = computeViewScale()

        panOffset.x = worldX - sx * newScale
        panOffset.y = worldY - sy * newScale
        clampPan()
        updateZoomState()
    }

    func pan(by deltaX: CGFloat, deltaY: CGFloat, viewSize: CGSize) {
        let scale = computeViewScale()
        panOffset.x -= Float(deltaX / viewSize.width) * scale
        panOffset.y -= Float(deltaY / viewSize.height) * scale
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

    /// Adaptive generation count per frame — auto-tuned to maintain ~60fps.
    private var stepsPerFrame: Int = 4
    private var lastFrameTime: CFAbsoluteTime = CACurrentMediaTime()

    func draw(in view: MTKView) {
        // Handle navigate requests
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

        // CPU-based stats on background thread every 120 frames — no GPU contention
        let shouldComputeStats = (frameCount == 0 || frameCount % 120 == 0) && !statsInFlight
        if shouldComputeStats {
            statsInFlight = true
            DispatchQueue.global(qos: .utility).async { [weak self] in
                guard let self else { return }

                // Flush GPU writes so CPU sees consistent soup data.
                // Without this, Apple Silicon caches can serve stale data
                // to CPU reads, causing partial/asymmetric L1 heatmaps.
                if let syncCB = self.engine.commandQueue.makeCommandBuffer() {
                    syncCB.commit()
                    syncCB.waitUntilCompleted()
                }

                // Populate L1 from CPU sampling (reads ~10MB, not 10GB)
                self.engine.populateL1FromCPU()

                // CPU entropy tracker
                let pop = self.engine.config.population
                let tape = self.engine.config.tapeLength
                let gen = self.engine.generation
                let ptr = self.engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: pop * tape)
                self.engine.entropyTracker.update(
                    soupPointer: ptr,
                    population: pop,
                    tapeLength: tape,
                    generation: gen
                )

                // Activity metric
                self.engine.updateActivityMetric()

                // Build mini-map CGImage from L1
                let l1Count = 256 * 256
                let l1Ptr = self.engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
                let image = self.buildMiniMapImage(l1Ptr: l1Ptr, count: l1Count)

                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.engine.miniMapImage = image
                    self.statsInFlight = false
                }
            }
        }

        // Adaptive frame pacing: adjust stepsPerFrame to maintain 60fps.
        let now = CACurrentMediaTime()
        let dt = now - lastFrameTime
        lastFrameTime = now
        if dt > 0.001 && dt < 1.0 {
            let targetDt = 1.0 / 60.0  // 16.67ms
            // Scale proportionally with safety margin
            let ratio = targetDt / dt
            let adjusted = Int(Double(stepsPerFrame) * ratio * 0.85)
            stepsPerFrame = max(1, min(adjusted, 500))
        }

        // BFF simulation steps — skip while L1 scan is in progress to keep soup
        // consistent (CPU reads soup buffer sequentially during L1 computation).
        if !statsInFlight {
            for _ in 0..<stepsPerFrame {
                engine.step(commandBuffer: commandBuffer)
            }
        }

        // Update visual params
        visualParams.viewOffset = panOffset
        visualParams.viewScale = computeViewScale()
        visualParams.zoomLevel = zoomLevel
        visualParams.screenWidth = Float(view.drawableSize.width)

        // Render
        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            return
        }
        renderEncoder.setRenderPipelineState(renderPipeline)
        renderEncoder.setFragmentBuffer(engine.soupBuffer, offset: 0, index: 0)

        var params = visualParams
        renderEncoder.setFragmentBytes(&params, length: MemoryLayout<VisualParams>.stride, index: 1)
        renderEncoder.setFragmentBuffer(engine.l1SummaryBuffer, offset: 0, index: 2)

        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        renderEncoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.commit()
        frameCount += 1
    }

    private func buildMiniMapImage(l1Ptr: UnsafePointer<Float>, count: Int) -> CGImage? {
        let size = 256
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        for i in 0..<min(count, size * size) {
            let ratio = l1Ptr[i]  // compression ratio [0, 1]
            // Remap [0.75, 1.0] → [0, 1] to match shader compressionToColor
            let t = max(Float(0), min(Float(1), (max(Float(0), min(Float(1), ratio)) - 0.75) * 4.0))
            let s: Float = 1.0 - t
            // Floor values match shader warmColor (dark red-brown, not black)
            let r = UInt8(min((s * s * 0.6 + s * 0.4 + 0.07), 1.0) * 255)
            let g = UInt8(min((s * s * s * 0.5 + s * s * 0.3 + 0.03), 1.0) * 255)
            let b = UInt8((s * s * s * s * 0.3) * 255)
            pixels[i * 4] = r
            pixels[i * 4 + 1] = g
            pixels[i * 4 + 2] = b
            pixels[i * 4 + 3] = 255
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(
            width: size, height: size,
            bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: size * 4,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil, shouldInterpolate: false,
            intent: .defaultIntent
        )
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
    var screenWidth: Float
}
