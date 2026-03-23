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
            l2GridWidth: 1024,
            entropyMin: 0.0,
            entropyMax: 8.0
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

    /// Number of BFF simulation steps per draw call.
    /// At 60fps with 2 steps/frame, we get 120 gens/sec (~8.3ms/gen).
    private let stepsPerFrame = 2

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

        // Compute stats every 120 frames (~2 sec at 60fps) to minimize stutter
        let shouldComputeStats = frameCount == 0 || frameCount % 120 == 0

        // Stats pass BEFORE steps so we see the current state (including initial random soup)
        if shouldComputeStats {
            engine.dispatchStats(commandBuffer: commandBuffer)
        }

        // Run multiple BFF simulation steps per frame for faster generation rate
        for _ in 0..<stepsPerFrame {
            engine.step(commandBuffer: commandBuffer)
        }

        // Update visual params with current zoom/pan and entropy range
        visualParams.viewOffset = panOffset
        visualParams.viewScale = computeViewScale()
        visualParams.zoomLevel = zoomLevel
        visualParams.entropyMin = engine.entropyMin
        visualParams.entropyMax = engine.entropyMax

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
                // Compute entropy min/max from L1 buffer (fast — just scan 65K floats)
                let l1Count = 256 * 256
                let l1Ptr = self.engine.l1SummaryBuffer.contents().bindMemory(to: Float.self, capacity: l1Count)
                var eMin: Float = 8.0
                var eMax: Float = 0.0
                for i in 0..<l1Count {
                    let v = l1Ptr[i]
                    if v > 0 {  // skip unused blocks
                        if v < eMin { eMin = v }
                        if v > eMax { eMax = v }
                    }
                }
                self.engine.entropyMin = eMin
                self.engine.entropyMax = eMax

                // CPU-side entropy tracking on background queue to avoid blocking
                let pop = self.engine.config.population
                let tape = self.engine.config.tapeLength
                let gen = self.engine.generation
                let ptr = self.engine.soupBuffer.contents().bindMemory(to: UInt8.self, capacity: pop * tape)
                DispatchQueue.global(qos: .utility).async { [weak self] in
                    guard let self else { return }
                    self.engine.entropyTracker.update(
                        soupPointer: ptr,
                        population: pop,
                        tapeLength: tape,
                        generation: gen
                    )

                    // Build mini-map CGImage from L1 data (much faster than Canvas with 65K fills)
                    let image = self.buildMiniMapImage(l1Ptr: l1Ptr, count: l1Count, eMin: eMin, eMax: eMax)
                    DispatchQueue.main.async {
                        self.engine.miniMapImage = image
                    }
                }
            }
        }
        commandBuffer.commit()
        frameCount += 1
    }

    /// Build a 256×256 CGImage from L1 entropy data — much faster than SwiftUI Canvas fills.
    private func buildMiniMapImage(l1Ptr: UnsafePointer<Float>, count: Int, eMin: Float, eMax: Float) -> CGImage? {
        let size = 256
        let range = eMax - eMin
        var pixels = [UInt8](repeating: 0, count: size * size * 4) // RGBA
        for i in 0..<min(count, size * size) {
            let v = l1Ptr[i]
            let e: Float
            if range > 0.01 {
                e = max(0, min(1, (v - eMin) / range))
            } else {
                e = max(0, min(1, v / 8.0))
            }
            let r = UInt8((1.0 - e) * 255)
            let gf: Float = 0.15 * (1.0 - abs(e - 0.5) * 2.0)
            let g = UInt8(gf * 255)
            let b = UInt8(e * 255)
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
    var l2GridWidth: UInt32
    var entropyMin: Float
    var entropyMax: Float
}
