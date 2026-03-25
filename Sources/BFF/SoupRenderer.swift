import Foundation
import Metal
import MetalKit

final class SoupRenderer: NSObject, MTKViewDelegate {
    let engine: SoupEngine
    let renderPipeline: MTLRenderPipelineState
    private var visualParams: VisualParams
    private var frameCount: UInt64 = 0
    private var statsInFlight = false

    // Frame recording
    var recordingDir: String? = nil
    private var recordedFrames: UInt64 = 0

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
            screenWidth: 1024
        )

        super.init()

        mtkView.delegate = self
        mtkView.device = engine.device
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1.0)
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
        let shouldComputeStats = (frameCount == 0 || frameCount % 30 == 0) && !statsInFlight
        if shouldComputeStats {
            statsInFlight = true
            DispatchQueue.global(qos: .utility).async { [weak self] in
                guard let self else { return }

                // Flush GPU writes so CPU sees consistent soup data.
                if let syncCB = self.engine.commandQueue.makeCommandBuffer() {
                    syncCB.commit()
                    syncCB.waitUntilCompleted()
                }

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

                // Build mini-map directly from soup content (matches shader's programBrightness)
                let image = self.buildMiniMapFromSoup(soupPtr: ptr, population: pop, tapeLength: tape)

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
        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        renderEncoder.endEncoding()

        commandBuffer.present(drawable)

        // Frame recording: capture drawable to PNG
        if let dir = recordingDir {
            let tex = drawable.texture
            let w = tex.width
            let h = tex.height
            let bytesPerRow = w * 4
            let frameNum = recordedFrames
            recordedFrames += 1

            commandBuffer.addCompletedHandler { _ in
                var pixels = [UInt8](repeating: 0, count: h * bytesPerRow)
                tex.getBytes(&pixels, bytesPerRow: bytesPerRow,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
                // BGRA → RGBA
                for i in stride(from: 0, to: pixels.count, by: 4) {
                    let b = pixels[i]; pixels[i] = pixels[i+2]; pixels[i+2] = b
                }
                let colorSpace = CGColorSpaceCreateDeviceRGB()
                if let provider = CGDataProvider(data: Data(pixels) as CFData),
                   let image = CGImage(width: w, height: h,
                                       bitsPerComponent: 8, bitsPerPixel: 32,
                                       bytesPerRow: bytesPerRow,
                                       space: colorSpace,
                                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                       provider: provider,
                                       decode: nil, shouldInterpolate: false,
                                       intent: .defaultIntent) {
                    let url = URL(fileURLWithPath: dir).appendingPathComponent(String(format: "frame_%06d.png", frameNum))
                    if let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) {
                        CGImageDestinationAddImage(dest, image, nil)
                        CGImageDestinationFinalize(dest)
                    }
                }
            }
        }

        commandBuffer.commit()
        frameCount += 1
    }

    /// Build mini-map by sampling the dominant BFF instruction per program — matches the shader's byteToColor.
    private func buildMiniMapFromSoup(soupPtr: UnsafePointer<UInt8>, population: Int, tapeLength: Int) -> CGImage? {
        // BFF byte → RGBA (matches shader's byteToColor, scaled to 0-255)
        func byteToRGBA(_ b: UInt8) -> (UInt8, UInt8, UInt8) {
            switch b {
            case 43:  return (38, 31, 26)     // + near-black
            case 45:  return (255, 64, 51)    // - bright red
            case 60:  return (38, 77, 204)    // < deep blue
            case 62:  return (77, 242, 242)   // > bright cyan
            case 123: return (140, 51, 204)   // { purple
            case 125: return (255, 102, 166)  // } hot pink
            case 46:  return (242, 255, 242)  // . near-white
            case 44:  return (51, 166, 140)   // , teal
            case 91:  return (255, 230, 38)   // [ bright yellow
            case 93:  return (255, 140, 26)   // ] orange
            default:  return (20, 20, 20)     // shouldn't appear
            }
        }

        let size = 256
        let gw = engine.gridWidth
        let gh = (population + gw - 1) / gw
        var pixels = [UInt8](repeating: 0, count: size * size * 4)

        for py in 0..<size {
            let row = py * gh / size
            for px in 0..<size {
                let col = px * gw / size
                let programIdx = row * gw + col
                let i = py * size + px

                guard programIdx < population else {
                    pixels[i * 4 + 3] = 255
                    continue
                }

                // Sample center byte of program (same mapping as shader)
                let base = programIdx * tapeLength
                let centerByte = soupPtr[base + tapeLength / 2]
                let (r, g, b) = byteToRGBA(centerByte)

                pixels[i * 4] = r
                pixels[i * 4 + 1] = g
                pixels[i * 4 + 2] = b
                pixels[i * 4 + 3] = 255
            }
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
    var screenWidth: Float
}
