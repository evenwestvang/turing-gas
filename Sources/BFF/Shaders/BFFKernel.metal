#include <metal_stdlib>
using namespace metal;

// PCG RNG (duplicated from Common.metal — SPM compiles .metal files independently)
inline uint pcg_random(thread uint2& state) {
    uint old_state = state.x;
    state.x = old_state * 747796405u + state.y;
    uint word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct SoupParams {
    uint population;
    uint tapeLength;
    uint maxSteps;
    uint interactionsPerFrame;
};

kernel void bff_step(
    device uchar* soup [[buffer(0)]],
    device uint2* seeds [[buffer(1)]],
    constant SoupParams& params [[buffer(2)]],
    device uint* activityCounts [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uchar workspace_pool[64 * 128];
    uint base = tid * 128;

    uint2 seed = seeds[id];

    uint population = params.population;
    uint tapeLength = params.tapeLength;
    uint maxSteps = params.maxSteps;

    uint idxA = pcg_random(seed) % population;
    uint idxB = pcg_random(seed) % population;
    for (int guard_count = 0; idxB == idxA && guard_count < 10; guard_count++)
        idxB = pcg_random(seed) % population;
    if (idxB == idxA) idxB = (idxA + 1) % population;

    uint totalLen = tapeLength * 2;
    for (uint i = 0; i < tapeLength; i++) {
        workspace_pool[base + i] = soup[idxA * tapeLength + i];
        workspace_pool[base + tapeLength + i] = soup[idxB * tapeLength + i];
    }

    uint ip = 0;
    uint head0 = 0;
    uint head1 = tapeLength;
    uint activeSteps = 0;

    for (uint step = 0; step < maxSteps; step++) {
        uchar cmd = workspace_pool[base + ip];
        switch (cmd) {
            case 43: workspace_pool[base + head0]++; activeSteps++; break;
            case 45: workspace_pool[base + head0]--; activeSteps++; break;
            case 60: head0 = (head0 == 0) ? totalLen - 1 : head0 - 1; activeSteps++; break;
            case 62: head0 = (head0 + 1) % totalLen; activeSteps++; break;
            case 123: head1 = (head1 == 0) ? totalLen - 1 : head1 - 1; activeSteps++; break;
            case 125: head1 = (head1 + 1) % totalLen; activeSteps++; break;
            case 46: workspace_pool[base + head1] = workspace_pool[base + head0]; activeSteps++; break;
            case 44: workspace_pool[base + head0] = workspace_pool[base + head1]; activeSteps++; break;
            case 91:
                activeSteps++;
                if (workspace_pool[base + head0] == 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip < totalLen - 1) {
                        ip++;
                        if (workspace_pool[base + ip] == 91) depth++;
                        if (workspace_pool[base + ip] == 93) depth--;
                    }
                    if (depth > 0) ip = saved_ip;
                }
                break;
            case 93:
                activeSteps++;
                if (workspace_pool[base + head0] != 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip > 0) {
                        ip--;
                        if (workspace_pool[base + ip] == 93) depth++;
                        if (workspace_pool[base + ip] == 91) depth--;
                    }
                    if (depth > 0) ip = saved_ip;
                }
                break;
            default: break;
        }
        ip = (ip + 1) % totalLen;
    }

    for (uint i = 0; i < tapeLength; i++) {
        soup[idxA * tapeLength + i] = workspace_pool[base + i];
        soup[idxB * tapeLength + i] = workspace_pool[base + tapeLength + i];
    }

    seeds[id] = seed;
    activityCounts[id] = activeSteps;
}
