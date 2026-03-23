import Foundation
import Metal
import MetalKit

final class SoupRenderer: NSObject, MTKViewDelegate {
    let engine: SoupEngine
    let renderPipeline: MTLRenderPipelineState
    private var visualParams: VisualParams

    init(engine: SoupEngine, mtkView: MTKView) throws {
        self.engine = engine

        guard let libURL = Bundle.module.url(forResource: "default", withExtension: "metallib") else {
            throw SoupError.noMetalLibrary
        }
        let library = try engine.device.makeLibrary(URL: libURL)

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
            viewScale: 1.0
        )

        super.init()
        mtkView.delegate = self
        mtkView.device = engine.device
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.04, green: 0.04, blue: 0.04, alpha: 1.0)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        engine.waitForFrame()

        guard let drawable = view.currentDrawable,
              let passDescriptor = view.currentRenderPassDescriptor,
              let commandBuffer = engine.commandQueue.makeCommandBuffer() else {
            engine.signalFrame()
            return
        }

        // Compute pass
        engine.step(commandBuffer: commandBuffer)

        if engine.generation % 60 == 0 {
            engine.dispatchStats(commandBuffer: commandBuffer)
        }

        // Render pass
        guard let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else {
            engine.signalFrame()
            return
        }
        renderEncoder.setRenderPipelineState(renderPipeline)
        renderEncoder.setFragmentBuffer(engine.soupBuffer, offset: 0, index: 0)

        var params = visualParams
        renderEncoder.setFragmentBytes(&params, length: MemoryLayout<VisualParams>.stride, index: 1)

        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        renderEncoder.endEncoding()

        commandBuffer.present(drawable)
        commandBuffer.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            if self.engine.generation % 60 == 0 {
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
            self.engine.signalFrame()
        }
        commandBuffer.commit()
    }
}

struct VisualParams {
    var population: UInt32
    var tapeLength: UInt32
    var gridWidth: UInt32
    var gridHeight: UInt32
    var viewOffset: SIMD2<Float>
    var viewScale: Float
}
