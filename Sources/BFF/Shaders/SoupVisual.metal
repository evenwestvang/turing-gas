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
    uint l2GridWidth;
    float entropyMin;
    float entropyMax;
};

// Map entropy value to a color, auto-scaled to the visible range.
// Low entropy (ordered) -> red, high entropy (random) -> blue
static float4 entropyToColor(float entropy, float eMin, float eMax) {
    // Auto-scale to visible range so small differences are visible
    float range = eMax - eMin;
    float e;
    if (range > 0.01f) {
        e = clamp((entropy - eMin) / range, 0.0f, 1.0f);
    } else {
        // Fallback to absolute scale when range is negligible
        e = clamp(entropy / 8.0f, 0.0f, 1.0f);
    }
    // Low entropy = red (interesting structure), high entropy = blue (random noise)
    float r = (1.0f - e);
    float g = 0.15f * (1.0f - abs(e - 0.5f) * 2.0f);
    float b = e;
    return float4(r, g, b, 1.0f);
}

fragment float4 soup_fragment(
    VertexOut in [[stage_in]],
    device const uchar* soup [[buffer(0)]],
    constant VisualParams& params [[buffer(1)]],
    device const float* l1Summary [[buffer(2)]],
    device const float* l2Summary [[buffer(3)]]
) {
    float2 uv = in.uv;

    // Transform UV from screen space to world (grid) space using viewOffset and viewScale
    float wx = params.viewOffset.x + uv.x * params.viewScale;
    float wy = params.viewOffset.y + uv.y * params.viewScale;

    // Background color
    float4 bg = float4(0.04f, 0.04f, 0.04f, 1.0f);

    if (params.zoomLevel < 1.0f) {
        // L1 summary level: 256x256 grid
        float l1Scale = float(params.l1GridWidth) / float(params.gridWidth);
        float l1x = wx * l1Scale;
        float l1y = wy * l1Scale;

        int ix = int(l1x);
        int iy = int(l1y);

        if (ix < 0 || iy < 0 || uint(ix) >= params.l1GridWidth || uint(iy) >= params.l1GridWidth) {
            return bg;
        }

        uint idx = uint(iy) * params.l1GridWidth + uint(ix);
        if (idx >= params.l1GridWidth * params.l1GridWidth) {
            return bg;
        }

        float entropy = l1Summary[idx];
        return entropyToColor(entropy, params.entropyMin, params.entropyMax);
    }
    else if (params.zoomLevel < 2.5f) {
        // L2 summary level: 1024x1024 grid
        float l2Scale = float(params.l2GridWidth) / float(params.gridWidth);
        float l2x = wx * l2Scale;
        float l2y = wy * l2Scale;

        int ix = int(l2x);
        int iy = int(l2y);

        if (ix < 0 || iy < 0 || uint(ix) >= params.l2GridWidth || uint(iy) >= params.l2GridWidth) {
            return bg;
        }

        uint idx = uint(iy) * params.l2GridWidth + uint(ix);
        if (idx >= params.l2GridWidth * params.l2GridWidth) {
            return bg;
        }

        float entropy = l2Summary[idx];
        return entropyToColor(entropy, params.entropyMin, params.entropyMax);
    }
    else {
        // Raw soup level: read first 3 bytes of each program as RGB
        int ix = int(wx);
        int iy = int(wy);

        if (ix < 0 || iy < 0 || uint(ix) >= params.gridWidth || uint(iy) >= params.gridHeight) {
            return bg;
        }

        uint programIdx = uint(iy) * params.gridWidth + uint(ix);
        if (programIdx >= params.population) {
            return bg;
        }

        uint offset = programIdx * params.tapeLength;
        uchar r = soup[offset];
        uchar g = soup[offset + 1];
        uchar b = soup[offset + 2];

        return float4(float(r) / 255.0f, float(g) / 255.0f, float(b) / 255.0f, 1.0f);
    }
}
