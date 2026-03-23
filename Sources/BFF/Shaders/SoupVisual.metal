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
    float zoomLevel;
    uint l1GridWidth;
    float screenWidth;
};

// Warm palette: low t = bright (interesting), high t = dark (noise)
static float4 warmColor(float t) {
    float s = 1.0f - clamp(t, 0.0f, 1.0f);
    float r = s * s * 0.6f + s * 0.4f;
    float g = s * s * s * 0.5f + s * s * 0.3f;
    float b = s * s * s * s * 0.3f;
    return float4(r, g, b, 1.0f);
}

// Per-program Shannon entropy → color. Maps [0, 8] to warm palette.
static float4 entropyToColor(float entropy) {
    return warmColor(entropy / 8.0f);
}

// Block compression ratio → color. Maps [0, 1] to warm palette.
// Low ratio = self-similar (bright), high ratio = random (dark).
static float4 compressionToColor(float ratio) {
    return warmColor(ratio);
}

// Compute Shannon entropy for a single program tape
static float programEntropy(device const uchar* soup, uint programIdx, uint tapeLength) {
    thread uchar counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint base = programIdx * tapeLength;
    for (uint i = 0; i < tapeLength; i++) {
        counts[soup[base + i]]++;
    }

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

// Grayscale byte visualization. BFF instructions slightly brighter.
static float4 byteToColor(uchar byte) {
    float v = float(byte) / 255.0f;
    bool isBFF = (byte == 43 || byte == 45 || byte == 60 || byte == 62 ||
                  byte == 123 || byte == 125 || byte == 46 || byte == 44 ||
                  byte == 91 || byte == 93);
    if (isBFF) {
        float brightness = v * 0.5f + 0.5f;
        return float4(brightness, brightness * 0.9f, brightness * 0.8f, 1.0f);
    }
    float g = v * 0.35f + 0.02f;
    return float4(g, g, g, 1.0f);
}

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]],
    device const float* l1Summary [[buffer(2)]]
) {
    float2 uv = in.uv;
    float wx = params.viewOffset.x + uv.x * params.viewScale;
    float wy = params.viewOffset.y + uv.y * params.viewScale;

    float4 bg = float4(0.04f, 0.04f, 0.04f, 1.0f);

    if (wx < 0.0f || wy < 0.0f || wx >= float(params.gridWidth) || wy >= float(params.gridHeight)) {
        return bg;
    }

    float pixelsPerProgram = params.screenWidth / params.viewScale;

    // --- 8×8 byte grid view ---
    if (pixelsPerProgram >= 8.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        float fx = fract(wx);
        float fy = fract(wy);

        // Border around each program
        if (fx < 0.04f || fx > 0.96f || fy < 0.04f || fy > 0.96f) {
            return float4(0.25f, 0.2f, 0.15f, 1.0f);
        }

        // Thin grid lines between byte cells
        float gx = fract(fx * 8.0f);
        float gy = fract(fy * 8.0f);
        if (gx < 0.06f || gy < 0.06f) {
            return float4(0.08f, 0.08f, 0.08f, 1.0f);
        }

        uint byteCol = min(uint(fx * 8.0f), 7u);
        uint byteRow = min(uint(fy * 8.0f), 7u);
        uint byteIdx = byteRow * 8 + byteCol;

        uint offset = programIdx * params.tapeLength + byteIdx;
        return byteToColor(soup[offset]);
    }

    // --- Per-program entropy (shader-computed) ---
    if (pixelsPerProgram >= 1.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        float entropy = programEntropy(soup, programIdx, params.tapeLength);
        return entropyToColor(entropy);
    }

    // --- L1 overview: block compression ratio ---
    float l1Scale = float(params.l1GridWidth) / float(params.gridWidth);
    uint l1x = min(uint(wx * l1Scale), params.l1GridWidth - 1);
    uint l1y = min(uint(wy * l1Scale), params.l1GridWidth - 1);
    uint idx = l1y * params.l1GridWidth + l1x;
    float ratio = l1Summary[idx];
    return compressionToColor(ratio);
}
