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
    float screenWidth;
};

// BFF instruction colors — high contrast, wide luminance range on black.
// + is "zero" (darkest). . is copy (brightest — replication signal).
static float4 byteToColor(uchar byte) {
    switch (byte) {
        case 43:  return float4(0.15, 0.12, 0.10, 1.0);  // + (zero): near-black
        case 45:  return float4(1.00, 0.25, 0.20, 1.0);  // - mutate: bright red
        case 60:  return float4(0.15, 0.30, 0.80, 1.0);  // < head0 left: deep blue
        case 62:  return float4(0.30, 0.95, 0.95, 1.0);  // > head0 right: bright cyan
        case 123: return float4(0.55, 0.20, 0.80, 1.0);  // { head1 left: purple
        case 125: return float4(1.00, 0.40, 0.65, 1.0);  // } head1 right: hot pink
        case 46:  return float4(0.95, 1.00, 0.95, 1.0);  // . copy h0→h1: near-white
        case 44:  return float4(0.20, 0.65, 0.55, 1.0);  // , copy h1→h0: teal
        case 91:  return float4(1.00, 0.90, 0.15, 1.0);  // [ loop begin: bright yellow
        case 93:  return float4(1.00, 0.55, 0.10, 1.0);  // ] loop end: orange
        default:  return float4(0.08, 0.08, 0.08, 1.0);  // shouldn't appear
    }
}

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]]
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

    // Map sub-program position to a byte index (8 cols × tapeLength/8 rows)
    float fx = fract(wx);
    float fy = fract(wy);
    uint byteCols = 8u;
    uint byteRows = params.tapeLength / byteCols;
    uint byteCol = min(uint(fx * float(byteCols)), byteCols - 1u);
    uint byteRow = min(uint(fy * float(byteRows)), byteRows - 1u);
    uint byteIdx = byteRow * byteCols + byteCol;

    ulong offset = ulong(programIdx) * ulong(params.tapeLength) + ulong(byteIdx);
    return byteToColor(soup[offset]);
}
