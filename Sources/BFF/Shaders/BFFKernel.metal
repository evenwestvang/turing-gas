#include <metal_stdlib>
using namespace metal;

// PCG RNG (duplicated from Common.metal — SPM compiles .metal files independently)
inline uint pcg_random(thread uint2& state) {
    uint old_state = state.x;
    state.x = old_state * 747796405u + state.y;
    uint word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Debiased modular reduction (Lemire's nearly-divisionless method).
// Plain `pcg_random() % bound` has up to 4% bias for non-power-of-2 bounds,
// which compounds into visible spatial banding over millions of interactions.
inline uint bounded_random(thread uint2& state, uint bound) {
    ulong m = ulong(pcg_random(state)) * ulong(bound);
    uint lo = uint(m);
    if (lo < bound) {
        uint threshold = (~bound + 1u) % bound;
        while (lo < threshold) {
            m = ulong(pcg_random(state)) * ulong(bound);
            lo = uint(m);
        }
    }
    return uint(m >> 32);
}

struct SoupParams {
    uint population;
    uint tapeLength;
    uint maxSteps;
    uint interactionsPerFrame;
    uint gridWidth;
    uint gridHeight;
    uint pairingMode;      // 0=random, 1=adjacent (3x3), 2=geometric (ctz)
    uint executionMode;    // 0=competition, 1=overwrite, 2=dual
};

// Maximum workspace per thread: 2 tapes × 256 bytes max = 512 bytes.
// At 64 threads/threadgroup: 32KB (Metal threadgroup limit).
kernel void bff_step(
    device uchar* soup [[buffer(0)]],
    device uint2* seeds [[buffer(1)]],
    constant SoupParams& params [[buffer(2)]],
    device uint* activityCounts [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // Dynamic workspace: 2 tapes per thread, up to 256 bytes each
    threadgroup uchar workspace_pool[64 * 512];
    uint tapeLength = params.tapeLength;
    uint base = tid * (tapeLength * 2);

    uint2 seed = seeds[id];
    seed.y |= 1u;  // PCG requires odd increment for full 2^32 period

    uint population = params.population;
    uint maxSteps = params.maxSteps;

    uint idxA = bounded_random(seed, population);

    // --- Partner selection based on pairing mode ---
    uint idxB;

    if (params.pairingMode == 0u) {
        // Random: uniform from entire population
        idxB = bounded_random(seed, population);
        if (idxB == idxA) idxB = (idxA + 1u) % population;

    } else {
        // Spatial modes need grid coordinates
        uint gridW = params.gridWidth;
        uint gridH = params.gridHeight;
        uint row_a = idxA / gridW;
        uint col_a = idxA % gridW;
        int dx, dy;

        if (params.pairingMode == 1u) {
            // Adjacent: uniform from 3x3 Moore neighborhood
            dx = int(bounded_random(seed, 3u)) - 1;
            dy = int(bounded_random(seed, 3u)) - 1;
        } else {
            // Geometric: exponentially-distributed distance via ctz()
            // ~50% ±1, ~25% ±2, ~12.5% ±4, ...
            uint r = pcg_random(seed);
            uint geo = ctz(r | 0x80000000u);           // 0-30, P(k) ≈ 2^(-k-1)
            uint dist = 1u << min(geo, 13u);            // 1, 2, 4, ..., 8192
            uint range = 2u * dist + 1u;
            dx = int(bounded_random(seed, range)) - int(dist);
            dy = int(bounded_random(seed, range)) - int(dist);
        }

        if (dx == 0 && dy == 0) dx = 1;

        int cb = ((int(col_a) + dx) % int(gridW) + int(gridW)) % int(gridW);
        int rb = ((int(row_a) + dy) % int(gridH) + int(gridH)) % int(gridH);
        idxB = uint(rb) * gridW + uint(cb);
        if (idxB >= population) idxB = (idxA + 1u) % population;
    }

    // Use 64-bit offsets for soup indexing — with 168M×64 byte soup (10GB),
    // uint32 overflows at index 67M (idx * 64 > 2^32).
    ulong offsetA = ulong(idxA) * ulong(tapeLength);
    ulong offsetB = ulong(idxB) * ulong(tapeLength);

    // --- Overwrite mode: just copy A → B, no execution ---
    if (params.executionMode == 1u) {
        for (uint i = 0; i < tapeLength; i++) {
            soup[offsetB + i] = soup[offsetA + i];
        }
        seeds[id] = seed;
        activityCounts[id] = 0;
        return;
    }

    // --- Load tapes into threadgroup workspace ---
    uint totalLen = tapeLength * 2;
    for (uint i = 0; i < tapeLength; i++) {
        workspace_pool[base + i] = soup[offsetA + i];
        workspace_pool[base + tapeLength + i] = soup[offsetB + i];
    }

    uint activeSteps = 0;

    if (params.executionMode == 2u) {
        // --- Dual pointer mode: both tapes execute in interleaved lockstep ---
        uint ipA = 0;           // Instruction pointer for tape A (starts at 0)
        uint ipB = tapeLength;  // Instruction pointer for tape B (starts at 64)
        uint headA0 = 0;            // A's primary data head
        uint headA1 = tapeLength;   // A's secondary data head
        uint headB0 = tapeLength;   // B's primary data head
        uint headB1 = 0;            // B's secondary data head
        uint deadRunA = 0;
        uint deadRunB = 0;
        bool aliveA = true;
        bool aliveB = true;

        for (uint step = 0; step < maxSteps; step++) {
            // --- A's turn ---
            if (aliveA) {
                uchar cmdA = workspace_pool[base + ipA];
                switch (cmdA) {
                    case 43: workspace_pool[base + headA0]++; activeSteps++; deadRunA = 0; break;
                    case 45: workspace_pool[base + headA0]--; activeSteps++; deadRunA = 0; break;
                    case 60: headA0 = (headA0 == 0) ? totalLen - 1 : headA0 - 1; activeSteps++; deadRunA = 0; break;
                    case 62: headA0 = (headA0 + 1) % totalLen; activeSteps++; deadRunA = 0; break;
                    case 123: headA1 = (headA1 == 0) ? totalLen - 1 : headA1 - 1; activeSteps++; deadRunA = 0; break;
                    case 125: headA1 = (headA1 + 1) % totalLen; activeSteps++; deadRunA = 0; break;
                    case 46: workspace_pool[base + headA1] = workspace_pool[base + headA0]; activeSteps++; deadRunA = 0; break;
                    case 44: workspace_pool[base + headA0] = workspace_pool[base + headA1]; activeSteps++; deadRunA = 0; break;
                    case 91:
                        activeSteps++; deadRunA = 0;
                        if (workspace_pool[base + headA0] == 0) {
                            uint saved = ipA;
                            int depth = 1;
                            while (depth > 0 && ipA < totalLen - 1) {
                                ipA++;
                                if (workspace_pool[base + ipA] == 91) depth++;
                                if (workspace_pool[base + ipA] == 93) depth--;
                            }
                            if (depth > 0) ipA = saved;
                        }
                        break;
                    case 93:
                        activeSteps++; deadRunA = 0;
                        if (workspace_pool[base + headA0] != 0) {
                            uint saved = ipA;
                            int depth = 1;
                            while (depth > 0 && ipA > 0) {
                                ipA--;
                                if (workspace_pool[base + ipA] == 93) depth++;
                                if (workspace_pool[base + ipA] == 91) depth--;
                            }
                            if (depth > 0) ipA = saved;
                        }
                        break;
                    default:
                        deadRunA++;
                        if (deadRunA >= totalLen) aliveA = false;
                        break;
                }
                ipA = (ipA + 1) % totalLen;
            }

            // --- B's turn ---
            if (aliveB) {
                uchar cmdB = workspace_pool[base + ipB];
                switch (cmdB) {
                    case 43: workspace_pool[base + headB0]++; activeSteps++; deadRunB = 0; break;
                    case 45: workspace_pool[base + headB0]--; activeSteps++; deadRunB = 0; break;
                    case 60: headB0 = (headB0 == 0) ? totalLen - 1 : headB0 - 1; activeSteps++; deadRunB = 0; break;
                    case 62: headB0 = (headB0 + 1) % totalLen; activeSteps++; deadRunB = 0; break;
                    case 123: headB1 = (headB1 == 0) ? totalLen - 1 : headB1 - 1; activeSteps++; deadRunB = 0; break;
                    case 125: headB1 = (headB1 + 1) % totalLen; activeSteps++; deadRunB = 0; break;
                    case 46: workspace_pool[base + headB1] = workspace_pool[base + headB0]; activeSteps++; deadRunB = 0; break;
                    case 44: workspace_pool[base + headB0] = workspace_pool[base + headB1]; activeSteps++; deadRunB = 0; break;
                    case 91:
                        activeSteps++; deadRunB = 0;
                        if (workspace_pool[base + headB0] == 0) {
                            uint saved = ipB;
                            int depth = 1;
                            while (depth > 0 && ipB < totalLen - 1) {
                                ipB++;
                                if (workspace_pool[base + ipB] == 91) depth++;
                                if (workspace_pool[base + ipB] == 93) depth--;
                            }
                            if (depth > 0) ipB = saved;
                        }
                        break;
                    case 93:
                        activeSteps++; deadRunB = 0;
                        if (workspace_pool[base + headB0] != 0) {
                            uint saved = ipB;
                            int depth = 1;
                            while (depth > 0 && ipB > 0) {
                                ipB--;
                                if (workspace_pool[base + ipB] == 93) depth++;
                                if (workspace_pool[base + ipB] == 91) depth--;
                            }
                            if (depth > 0) ipB = saved;
                        }
                        break;
                    default:
                        deadRunB++;
                        if (deadRunB >= totalLen) aliveB = false;
                        break;
                }
                ipB = (ipB + 1) % totalLen;
            }

            if (!aliveA && !aliveB) break;
        }
    } else {
        // --- Competition mode (original): A executes on shared buffer ---
        uint ip = 0;
        uint head0 = 0;
        uint head1 = tapeLength;
        uint deadRun = 0;

        for (uint step = 0; step < maxSteps; step++) {
            uchar cmd = workspace_pool[base + ip];
            switch (cmd) {
                case 43: workspace_pool[base + head0]++; activeSteps++; deadRun = 0; break;
                case 45: workspace_pool[base + head0]--; activeSteps++; deadRun = 0; break;
                case 60: head0 = (head0 == 0) ? totalLen - 1 : head0 - 1; activeSteps++; deadRun = 0; break;
                case 62: head0 = (head0 + 1) % totalLen; activeSteps++; deadRun = 0; break;
                case 123: head1 = (head1 == 0) ? totalLen - 1 : head1 - 1; activeSteps++; deadRun = 0; break;
                case 125: head1 = (head1 + 1) % totalLen; activeSteps++; deadRun = 0; break;
                case 46: workspace_pool[base + head1] = workspace_pool[base + head0]; activeSteps++; deadRun = 0; break;
                case 44: workspace_pool[base + head0] = workspace_pool[base + head1]; activeSteps++; deadRun = 0; break;
                case 91:
                    activeSteps++; deadRun = 0;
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
                    activeSteps++; deadRun = 0;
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
                default:
                    deadRun++;
                    if (deadRun >= totalLen) break;
                    break;
            }
            if (deadRun >= totalLen) break;
            ip = (ip + 1) % totalLen;
        }
    }

    // Write back both tapes (dual mode) or just B (competition mode)
    if (params.executionMode == 2u) {
        // Dual mode: both tapes are active participants, write both back
        for (uint i = 0; i < tapeLength; i++) {
            soup[offsetA + i] = workspace_pool[base + i];
            soup[offsetB + i] = workspace_pool[base + tapeLength + i];
        }
    } else {
        // Competition mode: only write back B (substrate) — matches paper semantics.
        for (uint i = 0; i < tapeLength; i++) {
            soup[offsetB + i] = workspace_pool[base + tapeLength + i];
        }
    }

    seeds[id] = seed;
    activityCounts[id] = activeSteps;
}
