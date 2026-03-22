#include <metal_stdlib>
using namespace metal;

// PCG-XSH-RR 32-bit output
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
