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

// Grayscale byte visualization — BFF instructions bright, others dark
static float4 byteToColor(uchar byte) {
    float v = float(byte) / 255.0f;
    bool isBFF = (byte == 43 || byte == 45 || byte == 60 || byte == 62 ||
                  byte == 123 || byte == 125 || byte == 46 || byte == 44 ||
                  byte == 91 || byte == 93);
    if (isBFF) {
        float brightness = v * 0.3f + 0.7f;
        return float4(brightness, brightness, brightness, 1.0f);
    }
    float g = v * 0.3f + 0.01f;
    return float4(g, g, g, 1.0f);
}

// Per-program hash for zoomed-out view — 4 weighted bytes for maximum variation
static float programBrightness(device const uchar* soup, ulong base, uint tapeLength) {
    uint q = tapeLength / 4;
    uint h = uint(soup[base]) + uint(soup[base + q]) * 7u +
             uint(soup[base + q * 2]) * 13u + uint(soup[base + q * 3]) * 19u;
    return float(h & 255u) / 255.0f;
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

    if (wx < 0.0f || wy < 0.0f || wx >= float(params.gridWidth) || wy >= float(params.gridHeight)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    uint col = uint(wx);
    uint row = uint(wy);
    uint programIdx = row * params.gridWidth + col;
    if (programIdx >= params.population) return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float pixelsPerProgram = params.screenWidth / params.viewScale;

    // --- Byte grid view (adapts to tape length: 8 cols, tapeLength/8 rows) ---
    uint byteCols = 8u;
    uint byteRows = params.tapeLength / byteCols;
    float minPixels = float(max(byteCols, byteRows));
    if (pixelsPerProgram >= minPixels) {
        float fx = fract(wx);
        float fy = fract(wy);

        // Dark border around each program
        if (fx < 0.04f || fx > 0.96f || fy < 0.04f || fy > 0.96f) {
            return float4(0.12f, 0.12f, 0.12f, 1.0f);
        }

        // Thin grid lines between byte cells
        float gx = fract(fx * float(byteCols));
        float gy = fract(fy * float(byteRows));
        if (gx < 0.06f || gy < 0.06f) {
            return float4(0.04f, 0.04f, 0.04f, 1.0f);
        }

        uint byteCol = min(uint(fx * float(byteCols)), byteCols - 1u);
        uint byteRow = min(uint(fy * float(byteRows)), byteRows - 1u);
        uint byteIdx = byteRow * byteCols + byteCol;
        if (byteIdx >= params.tapeLength) return float4(0.0f, 0.0f, 0.0f, 1.0f);

        ulong offset = ulong(programIdx) * ulong(params.tapeLength) + ulong(byteIdx);
        return byteToColor(soup[offset]);
    }

    // --- Per-program and zoomed-out: sample content directly ---
    ulong base = ulong(programIdx) * ulong(params.tapeLength);
    float b = programBrightness(soup, base, params.tapeLength);
    return float4(b, b, b, 1.0f);
}
