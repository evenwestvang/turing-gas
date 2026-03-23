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
};

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]]
) {
    float2 uv = in.uv;
    float px = uv.x * float(params.gridWidth);
    float py = uv.y * float(params.gridHeight);

    int ix = int(px);
    int iy = int(py);

    if (ix < 0 || iy < 0 || uint(ix) >= params.gridWidth || uint(iy) >= params.gridHeight) {
        return float4(0.04, 0.04, 0.04, 1.0);
    }

    uint programIdx = uint(iy) * params.gridWidth + uint(ix);
    if (programIdx >= params.population) {
        return float4(0.04, 0.04, 0.04, 1.0);
    }

    uint offset = programIdx * params.tapeLength;
    uchar r = soup[offset];
    uchar g = soup[offset + 1];
    uchar b = soup[offset + 2];

    return float4(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, 1.0);
}
