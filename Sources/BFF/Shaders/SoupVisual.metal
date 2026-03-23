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
// Floor values ensure random data is dark-red, not pure black (distinguishable from bg)
static float4 warmColor(float t) {
    float s = 1.0f - clamp(t, 0.0f, 1.0f);
    float r = s * s * 0.6f + s * 0.4f + 0.07f;
    float g = s * s * s * 0.5f + s * s * 0.3f + 0.03f;
    float b = s * s * s * s * 0.3f;
    return float4(r, g, b, 1.0f);
}

// Block compression ratio → color. Maps [0, 1] to warm palette.
// Low ratio = self-similar (bright), high ratio = random (dark).
// Remaps [0.75, 1.0] → [0, 1] — the actual interesting range for LZ4 compression.
static float4 compressionToColor(float ratio) {
    float t = clamp(ratio, 0.0f, 1.0f);
    t = clamp((t - 0.75f) * 4.0f, 0.0f, 1.0f);
    return warmColor(t);
}

// Cheap per-program hash from 4 sampled bytes — no thread-local storage needed
static float programHash(device const uchar* soup, uint programIdx, uint tapeLength) {
    uint base = programIdx * tapeLength;
    uint hash = soup[base] + soup[base + 16] * 7u + soup[base + 32] * 13u + soup[base + 48] * 19u;
    return float(hash % 256) / 256.0f;
}

// L1 compression ratio for a given grid cell
static float l1Ratio(device const float* l1Summary, uint col, uint row,
                      uint gridWidth, uint l1GridWidth) {
    float l1Scale = float(l1GridWidth) / float(gridWidth);
    uint l1x = min(uint(float(col) * l1Scale), l1GridWidth - 1);
    uint l1y = min(uint(float(row) * l1Scale), l1GridWidth - 1);
    return l1Summary[l1y * l1GridWidth + l1x];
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

    // --- 8×8 byte grid view with entropy tint ---
    if (pixelsPerProgram >= 8.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        // Get L1 compression ratio for entropy tint
        float ratio = l1Ratio(l1Summary, col, row, params.gridWidth, params.l1GridWidth);
        float4 tint = compressionToColor(ratio);

        float fx = fract(wx);
        float fy = fract(wy);

        // Border around each program — tinted by compression
        if (fx < 0.04f || fx > 0.96f || fy < 0.04f || fy > 0.96f) {
            return mix(float4(0.25f, 0.2f, 0.15f, 1.0f), tint, 0.5f);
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
        float4 byteColor = byteToColor(soup[offset]);
        // Blend 20% entropy tint into byte color
        return mix(byteColor, tint, 0.2f);
    }

    // --- Per-program view: L1 compression + per-program variation ---
    if (pixelsPerProgram >= 1.0f) {
        uint col = uint(wx);
        uint row = uint(wy);
        uint programIdx = row * params.gridWidth + col;
        if (programIdx >= params.population) return bg;

        // L1 compression sets base color
        float ratio = l1Ratio(l1Summary, col, row, params.gridWidth, params.l1GridWidth);

        // Per-program variation from cheap 4-byte hash (±10%)
        float h = programHash(soup, programIdx, params.tapeLength);
        ratio = clamp(ratio + (h - 0.5f) * 0.2f, 0.0f, 1.0f);

        // Subtle program borders when zoomed enough
        if (pixelsPerProgram >= 3.0f) {
            float fx = fract(wx);
            float fy = fract(wy);
            if (fx < 0.03f || fx > 0.97f || fy < 0.03f || fy > 0.97f) {
                return float4(0.12f, 0.09f, 0.06f, 1.0f);
            }
        }

        return compressionToColor(ratio);
    }

    // --- L1 overview: block compression ratio ---
    float l1Scale = float(params.l1GridWidth) / float(params.gridWidth);
    uint l1x = min(uint(wx * l1Scale), params.l1GridWidth - 1);
    uint l1y = min(uint(wy * l1Scale), params.l1GridWidth - 1);
    uint idx = l1y * params.l1GridWidth + l1x;
    float ratio = l1Summary[idx];
    return compressionToColor(ratio);
}
