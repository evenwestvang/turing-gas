#include <metal_stdlib>
using namespace metal;

float shannon_entropy_from_counts(thread uint* counts, uint total) {
    if (total == 0) return 0.0;
    float entropy = 0.0;
    float ftotal = float(total);
    for (int i = 0; i < 256; i++) {
        if (counts[i] > 0) {
            float p = float(counts[i]) / ftotal;
            entropy -= p * log2(p);
        }
    }
    return entropy;
}

kernel void compute_l1_summary(
    device const uchar* soup [[buffer(0)]],
    device float* l1Summary [[buffer(1)]],
    constant uint& population [[buffer(2)]],
    constant uint& tapeLength [[buffer(3)]],
    constant uint& blockSize [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    uint startIdx = id * blockSize;
    if (startIdx >= population) {
        l1Summary[id] = 0.0;
        return;
    }
    uint endIdx = min(startIdx + blockSize, population);

    thread uint counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint totalBytes = 0;
    for (uint prog = startIdx; prog < endIdx; prog++) {
        uint offset = prog * tapeLength;
        for (uint b = 0; b < tapeLength; b++) {
            counts[soup[offset + b]]++;
            totalBytes++;
        }
    }

    l1Summary[id] = shannon_entropy_from_counts(counts, totalBytes);
}

kernel void compute_l2_summary(
    device const uchar* soup [[buffer(0)]],
    device float* l2Summary [[buffer(1)]],
    constant uint& population [[buffer(2)]],
    constant uint& tapeLength [[buffer(3)]],
    constant uint& blockSize [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    uint startIdx = id * blockSize;
    if (startIdx >= population) {
        l2Summary[id] = 0.0;
        return;
    }
    uint endIdx = min(startIdx + blockSize, population);

    thread uint counts[256];
    for (int i = 0; i < 256; i++) counts[i] = 0;

    uint totalBytes = 0;
    for (uint prog = startIdx; prog < endIdx; prog++) {
        uint offset = prog * tapeLength;
        for (uint b = 0; b < tapeLength; b++) {
            counts[soup[offset + b]]++;
            totalBytes++;
        }
    }

    l2Summary[id] = shannon_entropy_from_counts(counts, totalBytes);
}
