#include <metal_stdlib>
using namespace metal;

inline uint pcg_random(thread uint2& state) {
    uint old_state = state.x;
    state.x = old_state * 747796405u + state.y;
    uint word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}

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
    uint pairingMode;      // 0=random, 1=adjacent, 2=geometric
    uint executionMode;    // 0=base (both written back), 1=competition (only B)
    uint options;          // bit 0: fixedBudgetCompute
};

// BFF instruction set — 10 opcodes. + and - cycle through these.
constant uchar BFF_OPCODES[10] = {43, 44, 45, 46, 60, 62, 91, 93, 123, 125};

inline uint bff_index(uchar b) {
    switch (b) {
        case 43:  return 0;  case 44:  return 1;  case 45:  return 2;
        case 46:  return 3;  case 60:  return 4;  case 62:  return 5;
        case 91:  return 6;  case 93:  return 7;  case 123: return 8;
        case 125: return 9;  default:  return 0;
    }
}

inline void build_bracket_table(
    threadgroup const uchar* ws, uint base, uint totalLen, thread uint16_t* table
) {
    for (uint i = 0; i < totalLen; i++) table[i] = 0xFFFFu;
    uint16_t bstack[32];
    uint stTop = 0;
    for (uint i = 0; i < totalLen; i++) {
        uchar b = ws[base + i];
        if (b == 91u) {
            if (stTop < 32u) bstack[stTop++] = uint16_t(i);
        } else if (b == 93u) {
            if (stTop > 0u) {
                stTop--;
                table[bstack[stTop]] = uint16_t(i);
                table[i] = bstack[stTop];
            }
        }
    }
}

kernel void bff_step(
    device uchar* soup [[buffer(0)]],
    device uint2* seeds [[buffer(1)]],
    constant SoupParams& params [[buffer(2)]],
    device uint* activityCounts [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uchar workspace_pool[64 * 512];
    uint tapeLength = params.tapeLength;
    uint base = tid * (tapeLength * 2);

    uint2 seed = seeds[id];
    seed.y |= 1u;

    uint population = params.population;
    uint maxSteps = params.maxSteps;
    bool fixedBudget = (params.options & 1u) != 0u;

    uint idxA = bounded_random(seed, population);

    // --- Partner selection ---
    uint idxB;
    if (params.pairingMode == 0u) {
        idxB = bounded_random(seed, population);
        if (idxB == idxA) idxB = (idxA + 1u) % population;
    } else {
        uint gridW = params.gridWidth;
        uint gridH = params.gridHeight;
        uint row_a = idxA / gridW;
        uint col_a = idxA % gridW;
        int dx, dy;
        if (params.pairingMode == 1u) {
            dx = int(bounded_random(seed, 3u)) - 1;
            dy = int(bounded_random(seed, 3u)) - 1;
        } else {
            uint r = pcg_random(seed);
            uint geo = ctz(r | 0x80000000u);
            uint dist = 1u << min(geo, 13u);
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

    ulong offsetA = ulong(idxA) * ulong(tapeLength);
    ulong offsetB = ulong(idxB) * ulong(tapeLength);

    // --- Load tapes ---
    uint totalLen = tapeLength * 2;
    for (uint i = 0; i < tapeLength; i++) {
        workspace_pool[base + i] = soup[offsetA + i];
        workspace_pool[base + tapeLength + i] = soup[offsetB + i];
    }

    // --- Horizontal gene transfer (competition mode only, ~0.1% rate) ---
    // Bacterial conjugation: rare but transfers large segments.
    if (params.executionMode == 1u) {
        uint r = pcg_random(seed);
        if ((r & 0x3FFu) == 0u) {  // ~0.1% chance (1/1024)
            uint maxSegLen = max(1u, tapeLength / 4u);
            uint segLen = bounded_random(seed, maxSegLen) + 1u;
            uint startA = bounded_random(seed, tapeLength - segLen + 1u);
            uint startB = bounded_random(seed, tapeLength - segLen + 1u);
            for (uint i = 0; i < segLen; i++) {
                uchar tmp = workspace_pool[base + startA + i];
                workspace_pool[base + startA + i] = workspace_pool[base + tapeLength + startB + i];
                workspace_pool[base + tapeLength + startB + i] = tmp;
            }
        }
    }

    // --- Bracket table ---
    thread uint16_t bracketTable[512];
    build_bracket_table(workspace_pool, base, totalLen, bracketTable);

    // --- BFF interpreter ---
    uint ip = 0;
    uint head0 = 0;
    uint head1 = tapeLength;
    uint activeSteps = 0;
    uint lastRealStep = maxSteps;  // track actual termination point for budget mode

    for (uint step = 0; step < maxSteps; step++) {
        uchar cmd = workspace_pool[base + ip];
        switch (cmd) {
            case 43: { // + : cycle to next BFF instruction
                uint idx = bff_index(workspace_pool[base + head0]);
                workspace_pool[base + head0] = BFF_OPCODES[(idx + 1u) % 10u];
                activeSteps++; break;
            }
            case 45: { // - : cycle to previous BFF instruction
                uint idx = bff_index(workspace_pool[base + head0]);
                workspace_pool[base + head0] = BFF_OPCODES[(idx + 9u) % 10u];
                activeSteps++; break;
            }
            case 60: head0 = (head0 == 0) ? totalLen - 1 : head0 - 1; activeSteps++; break;
            case 62: head0 = (head0 + 1) % totalLen; activeSteps++; break;
            case 123: head1 = (head1 == 0) ? totalLen - 1 : head1 - 1; activeSteps++; break;
            case 125: head1 = (head1 + 1) % totalLen; activeSteps++; break;
            case 46: workspace_pool[base + head1] = workspace_pool[base + head0]; activeSteps++; break;
            case 44: workspace_pool[base + head0] = workspace_pool[base + head1]; activeSteps++; break;
            case 91: // [ — skip if cell is '+' (the "zero" instruction)
                activeSteps++;
                if (workspace_pool[base + head0] == 43u) {
                    uint16_t target = bracketTable[ip];
                    if (target != 0xFFFFu && workspace_pool[base + target] == 93u) {
                        ip = uint(target);
                    } else {
                        uint saved_ip = ip;
                        int depth = 1;
                        while (depth > 0 && ip < totalLen - 1) {
                            ip++;
                            if (workspace_pool[base + ip] == 91) depth++;
                            if (workspace_pool[base + ip] == 93) depth--;
                        }
                        if (depth > 0) ip = saved_ip;
                    }
                } else {
                    // Tight [] loop detection
                    uint16_t target = bracketTable[ip];
                    if (target != 0xFFFFu && target == uint16_t(ip + 1u)) {
                        lastRealStep = step;
                        activeSteps += (maxSteps - step - 1u);
                        step = maxSteps;
                    }
                }
                break;
            case 93: // ] — loop back if cell is NOT '+' (zero)
                activeSteps++;
                if (workspace_pool[base + head0] != 43u) {
                    uint16_t target = bracketTable[ip];
                    if (target != 0xFFFFu && workspace_pool[base + target] == 91u) {
                        if (uint(target) + 1u == ip) {
                            lastRealStep = step;
                            activeSteps += (maxSteps - step - 1u);
                            step = maxSteps;
                        } else {
                            ip = uint(target);
                        }
                    } else {
                        uint saved_ip = ip;
                        int depth = 1;
                        while (depth > 0 && ip > 0) {
                            ip--;
                            if (workspace_pool[base + ip] == 93) depth++;
                            if (workspace_pool[base + ip] == 91) depth--;
                        }
                        if (depth > 0) ip = saved_ip;
                    }
                }
                break;
            default: break;
        }
        if (step >= maxSteps) break;
        ip = (ip + 1) % totalLen;
    }

    // --- Write back ---
    if (params.executionMode == 1u) {
        for (uint i = 0; i < tapeLength; i++) {
            soup[offsetB + i] = workspace_pool[base + tapeLength + i];
        }
    } else {
        for (uint i = 0; i < tapeLength; i++) {
            soup[offsetA + i] = workspace_pool[base + i];
            soup[offsetB + i] = workspace_pool[base + tapeLength + i];
        }
    }

    // --- Fixed budget compute: efficient programs spread to nearby neighbors ---
    // Copies ∝ steps used before hitting a tight loop. Uses geometric distance
    // so takeover spreads as a spatial wave, preserving frontier competition.
    if (fixedBudget && params.pairingMode == 2u) {
        uint stepsUsed = min(lastRealStep, maxSteps);
        uint extraCopies = min(stepsUsed / max(tapeLength, 1u), 8u);
        uint gridW = params.gridWidth;
        uint gridH = params.gridHeight;
        uint row_a = idxA / gridW;
        uint col_a = idxA % gridW;
        for (uint c = 0; c < extraCopies; c++) {
            // Geometric distance for copy targets (same distribution as pairing)
            uint r = pcg_random(seed);
            uint geo = ctz(r | 0x80000000u);
            uint dist = 1u << min(geo, 13u);
            uint range = 2u * dist + 1u;
            int dx = int(bounded_random(seed, range)) - int(dist);
            int dy = int(bounded_random(seed, range)) - int(dist);
            if (dx == 0 && dy == 0) dx = 1;
            int tc = ((int(col_a) + dx) % int(gridW) + int(gridW)) % int(gridW);
            int tr = ((int(row_a) + dy) % int(gridH) + int(gridH)) % int(gridH);
            uint targetIdx = uint(tr) * gridW + uint(tc);
            if (targetIdx < population) {
                ulong targetOffset = ulong(targetIdx) * ulong(tapeLength);
                for (uint i = 0; i < tapeLength; i++) {
                    soup[targetOffset + i] = soup[offsetA + i];
                }
            }
        }
    }

    seeds[id] = seed;
    activityCounts[id] = activeSteps;
}
