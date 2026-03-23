#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut soup_vertex(uint vid [[vertex_id]]) {
    VertexOut out;
    float2 positions[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    float2 uvs[3] = { float2(0, 1), float2(2, 1), float2(0, -1) };
    out.position = float4(positions[vid], 0, 1);
    out.uv = uvs[vid];
    return out;
}

struct VisualParams {
    uint population;
    uint tapeLength;
    uint gridWidth;
    uint gridHeight;
    float2 viewOffset;
    float viewScale;
    float zoomLevel;      // kept for ZoomState sync but not used for level switching
    uint l1GridWidth;
    uint l2GridWidth;
    float screenWidth;    // drawable width in pixels
};

// Fixed-scale entropy to color. Absolute [0, 8] range so real changes are visible.
// Low entropy (ordered/interesting) → bright warm (white/amber)
// High entropy (random/noise) → dark
static float4 entropyToColor(float entropy) {
    float t = clamp(entropy / 8.0f, 0.0f, 1.0f); // 0 = zero entropy, 1 = max random
    // Invert: bright for low entropy, dark for high
    float s = 1.0f - t;
    // Warm palette: black → deep orange → amber → white
    float r = s * s * 0.6f + s * 0.4f;
    float g = s * s * s * 0.5f + s * s * 0.3f;
    float b = s * s * s * s * 0.3f;
    return float4(r, g, b, 1.0f);
}

// Compute Shannon entropy for a single program tape (inline, for per-program zoom)
static float programEntropy(device const uchar* soup, uint programIdx, uint tapeLength) {
    // Count byte frequencies
    thread uchar counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint base = programIdx * tapeLength;
    for (uint i = 0; i < tapeLength; i++) {
        counts[soup[base + i]]++;
    }

    // Shannon entropy
    float ftotal = float(tapeLength);
    float entropy = 0.0f;
    for (int i = 0; i < 256; i++) {
        if (counts[i] > 0) {
            float p = float(counts[i]) / ftotal;
            entropy -= p * log2(p);
        }
    }
    return entropy;
}

// Grayscale byte visualization. BFF instructions slightly brighter to stand out.
static float4 byteToColor(uchar byte) {
    float v = float(byte) / 255.0f;
    // BFF instructions: + - < > { } . , [ ]
    bool isBFF = (byte == 43 || byte == 45 || byte == 60 || byte == 62 ||
                  byte == 123 || byte == 125 || byte == 46 || byte == 44 ||
                  byte == 91 || byte == 93);
    if (isBFF) {
        // Slightly brighter with a warm tint
        float brightness = v * 0.5f + 0.5f;
        return float4(brightness, brightness * 0.9f, brightness * 0.8f, 1.0f);
    }
    // Non-instruction: plain grayscale, dimmed
    float g = v * 0.35f + 0.02f;
    return float4(g, g, g, 1.0f);
}

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]],
    device const float* l1Summary [[buffer(2)]],
    device const float* l2Summary [[buffer(3)]]
) {
    float2 uv = in.uv;

    // Transform UV to world (program grid) space
    float wx = params.viewOffset.x + uv.x * params.viewScale;
    float wy = params.viewOffset.y + uv.y * params.viewScale;

    float4 bg = float4(0.04f, 0.04f, 0.04f, 1.0f);

    // Bounds check
    if (wx < 0.0f || wy < 0.0f || wx >= float(params.gridWidth) || wy >= float(params.gridHeight)) {
        return bg;
    }

    // How many screen pixels per program cell?
    float pixelsPerProgram = params.screenWidth / params.viewScale;

    // --- Tape grid view: each program shown as 8×8 byte grid ---
    if (pixelsPerProgram >= 8.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        // Position within the program cell [0, 1)
        float fx = fract(wx);
        float fy = fract(wy);

        // Map to 8×8 grid (64 bytes)
        uint byteCol = min(uint(fx * 8.0f), 7u);
        uint byteRow = min(uint(fy * 8.0f), 7u);
        uint byteIdx = byteRow * 8 + byteCol;

        // Border around each program (drawn first, outermost)
        if (fx < 0.04f || fx > 0.96f || fy < 0.04f || fy > 0.96f) {
            return float4(0.25f, 0.2f, 0.15f, 1.0f);  // warm dark border
        }

        // Thin grid lines between byte cells
        float gx = fract(fx * 8.0f);
        float gy = fract(fy * 8.0f);
        if (gx < 0.06f || gy < 0.06f) {
            return float4(0.08f, 0.08f, 0.08f, 1.0f);
        }

        uint offset = programIdx * params.tapeLength + byteIdx;
        return byteToColor(soup[offset]);
    }

    // --- Per-program entropy: compute inline ---
    if (pixelsPerProgram >= 1.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        float entropy = programEntropy(soup, programIdx, params.tapeLength);
        return entropyToColor(entropy);
    }

    // --- Summary buffer levels (seamless transition based on resolution) ---
    // L2 covers gridWidth with l2GridWidth cells. Each L2 cell spans gridWidth/l2GridWidth programs.
    // Use L2 when it provides at least 0.5 pixels per cell, otherwise fall back to L1.
    float l2CellSize = float(params.gridWidth) / float(params.l2GridWidth);
    float l2PixelsPerCell = pixelsPerProgram / l2CellSize; // actually: screenWidth / (viewScale / l2CellSize)

    // Simpler: L2 cells per screen pixel
    float l2Scale = float(params.l2GridWidth) / float(params.gridWidth);
    float l2ScreenRes = l2Scale / (params.screenWidth / params.viewScale); // L2 cells per pixel
    // Hmm, let me think about this more simply.
    // pixelsPerL2Cell = pixelsPerProgram * (gridWidth / l2GridWidth)
    float pixelsPerL2Cell = pixelsPerProgram * float(params.gridWidth) / float(params.l2GridWidth);

    if (pixelsPerL2Cell >= 0.5f) {
        // L2 resolution is adequate
        uint l2x = min(uint(wx * l2Scale), params.l2GridWidth - 1);
        uint l2y = min(uint(wy * l2Scale), params.l2GridWidth - 1);
        uint idx = l2y * params.l2GridWidth + l2x;
        float entropy = l2Summary[idx];
        return entropyToColor(entropy);
    }

    // L1 for most zoomed out
    float l1Scale = float(params.l1GridWidth) / float(params.gridWidth);
    uint l1x = min(uint(wx * l1Scale), params.l1GridWidth - 1);
    uint l1y = min(uint(wy * l1Scale), params.l1GridWidth - 1);
    uint idx = l1y * params.l1GridWidth + l1x;
    float entropy = l1Summary[idx];
    return entropyToColor(entropy);
}
