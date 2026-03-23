# BFF Computational Life — Design Spec

Based on "Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction" (Agüera y Arcas et al., 2024, Google DeepMind).

## Overview

A GPU-accelerated primordial soup simulator where digital organisms emerge through interaction. Programs written in BFF (a Brainfuck variant with unified code/data memory) are randomly paired, executed together, and returned to the soup. Over time, self-replicating programs emerge from pure noise.

**Platform**: macOS, Swift + Metal + SwiftUI
**Target hardware**: Apple M4 Max (128GB unified memory, ~546 GB/s bandwidth)
**Build system**: Swift Package Manager

## The BFF Language

Standard Brainfuck separates code and data. BFF merges them into a single 1D tape (unified memory).

**Tape**: A fixed-length buffer of 8-bit unsigned integers (0–255).

**Instruction set (10 commands):**

| Byte | Command | Action |
|------|---------|--------|
| `+` (43) | Increment | `tape[head0] += 1` (wraps at 255) |
| `-` (45) | Decrement | `tape[head0] -= 1` (wraps at 0) |
| `<` (60) | Move head0 left | `head0 -= 1` (wraps at workspace boundary, i.e., 0..totalLen-1) |
| `>` (62) | Move head0 right | `head0 += 1` (wraps at workspace boundary) |
| `{` (123) | Move head1 left | `head1 -= 1` (wraps at workspace boundary) |
| `}` (125) | Move head1 right | `head1 += 1` (wraps at workspace boundary) |
| `.` (46) | Copy h0→h1 | `tape[head1] = tape[head0]` |
| `,` (44) | Copy h1→h0 | `tape[head0] = tape[head1]` |
| `[` (91) | Jump forward | If `tape[head0] == 0`, jump IP past matching `]` |
| `]` (93) | Jump backward | If `tape[head0] != 0`, jump IP back to matching `[` |

Any byte not matching these 10 values is a **no-op** — the instruction pointer advances without side effects. This means random noise is mostly inert, and structured BFF programs are rare islands of activity.

**Bracket matching**: Brackets are matched by scanning forward/backward through the tape, counting nesting depth. If no matching bracket is found within the tape, treat as no-op.

## Soup Simulation

### Interaction Rule

A **generation** is defined as one frame dispatch = `interactionsPerFrame` pair interactions processed. The generation counter increments once per frame, regardless of frame rate. Each generation consists of:

1. Randomly select two tapes A and B from the soup (by index).
2. Concatenate into a 128-byte workspace: `[A₀..A₆₃ | B₀..B₆₃]`.
3. Initialize: `IP = 0`, `head0 = 0`, `head1 = tapeLength` (i.e., 64).
4. Execute the BFF interpreter for `stepsPerInteraction` steps (default 8192).
5. Split workspace back into two tapes and write back to the soup buffer.

### Parameters (all configurable)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `population` | Fill available RAM | Number of programs in the soup |
| `tapeLength` | 64 | Bytes per program |
| `stepsPerInteraction` | 8192 | BFF execution steps per pair |
| `interactionsPerFrame` | Auto-tuned (see Performance) | Pairs processed per frame |

### Initialization

Pure random bytes. Every tape filled with uniform random values 0–255. Emergence must bootstrap entirely from noise.

### Persistence

Fresh start on each launch. Save/load snapshots deferred to a future version.

## Architecture

### Project Structure

```
bff/
├── Package.swift
├── Sources/
│   ├── BFFApp.swift              # SwiftUI app entry point + window
│   ├── SoupEngine.swift          # Simulation controller, buffer management
│   ├── SoupRenderer.swift        # Metal render pipeline (visualization)
│   ├── SoupView.swift            # SwiftUI MetalKit view wrapper
│   ├── EntropyTracker.swift      # Periodic entropy/compression stats
│   └── Shaders/
│       ├── BFFKernel.metal       # Compute shader (BFF interpreter)
│       └── SoupVisual.metal      # Fragment/vertex shader (byte→color)
└── docs/
```

### Data Flow

```
┌─────────────────────────────────────────────────┐
│                  MTLBuffer (shared)              │
│         population × tapeLength bytes            │
│              zero-copy unified memory            │
└──────┬──────────────────────────────┬────────────┘
       │                              │
       ▼                              ▼
┌──────────────┐              ┌──────────────────┐
│ BFF Compute  │              │ Visual Fragment   │
│   Kernel     │              │    Shader         │
│              │              │                   │
│ Each thread: │              │ Reads buffer      │
│ 1. Pick pair │              │ directly, maps    │
│ 2. Load to   │              │ bytes → colors    │
│    thread mem│              │                   │
│ 3. Execute   │              │ Continuous zoom   │
│    8192 steps│              │ from mini-map to  │
│ 4. Write back│              │ individual tapes  │
└──────────────┘              └──────────────────┘
       │
       ▼ (periodically, on CPU)
┌──────────────┐
│ Entropy      │
│ Tracker      │
│              │
│ Sample buffer│
│ Compute stats│
│ Update ranking│
└──────────────┘
```

### SoupEngine

Owns the simulation state and Metal pipeline:

- Allocates the soup `MTLBuffer` with `.storageModeShared` (zero-copy on Apple Silicon).
- At startup, fills buffer with random bytes via `arc4random_buf` or Metal fill kernel.
- Each frame:
  1. Encodes the BFF compute kernel dispatch.
  2. Encodes the visualization render pass.
  3. Commits the command buffer.
- Maintains a generation counter.
- Provides the buffer reference to both compute and render pipelines.

**Population sizing**: At launch, queries available system memory via `os_proc_available_memory()`, reserves ~20% for system overhead, and allocates the rest as soup. For 128 GiB M4 Max: approximately 102 GiB usable → ~1.72 billion programs at 64 bytes each. If allocation fails, halve the population and retry until it succeeds.

### Random Number Generation

The compute kernel needs fast, independent random number generation per thread. Use **PCG (Permuted Congruential Generator)** — compact state (two `uint` values per thread), good statistical properties, no thread contention.

Seed buffer: A secondary `MTLBuffer` holding `2 × threadCount` uint32 values, initialized from `arc4random` at startup. Each thread reads/updates its own seed pair.

## BFF Compute Kernel

### PCG Random Number Generator

```metal
// PCG-XSH-RR 32-bit output, 64-bit state (stored as uint2)
uint pcg_random(thread uint2* state) {
    uint old_state = state->x;
    // Advance state: state = state * 6364136223846793005 + increment
    // Using 32-bit approximation for Metal:
    state->x = old_state * 747796405u + state->y;
    // XSH-RR output function
    uint word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    return (word >> 22u) ^ word;
}
```

### Kernel

**Memory strategy**: Use `threadgroup` memory instead of `thread`-local arrays. Thread-local arrays with dynamic indexing cause register spill on Apple GPUs, collapsing occupancy. A threadgroup-shared pool with per-thread slices makes the allocation explicit.

```metal
kernel void bff_step(
    device uchar* soup [[buffer(0)]],
    device uint2* seeds [[buffer(1)]],
    constant uint& population [[buffer(2)]],
    constant uint& tapeLength [[buffer(3)]],
    constant uint& maxSteps [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // Threadgroup workspace pool: 128 bytes per thread, 64 threads per group
    threadgroup uchar workspace_pool[64 * 128];
    uint base = tid * 128;

    // 1. Load thread-local RNG state
    uint2 seed = seeds[id];

    // 2. Pick two random tape indices (with collision guard, max 10 attempts)
    uint idxA = pcg_random(&seed) % population;
    uint idxB = pcg_random(&seed) % population;
    for (int guard = 0; idxB == idxA && guard < 10; guard++)
        idxB = pcg_random(&seed) % population;
    if (idxB == idxA) idxB = (idxA + 1) % population;

    // 3. Load tapes into threadgroup workspace
    uint totalLen = tapeLength * 2;
    for (uint i = 0; i < tapeLength; i++) {
        workspace_pool[base + i] = soup[idxA * tapeLength + i];
        workspace_pool[base + tapeLength + i] = soup[idxB * tapeLength + i];
    }

    // 4. BFF interpreter
    uint ip = 0;
    uint head0 = 0;
    uint head1 = tapeLength;

    for (uint step = 0; step < maxSteps; step++) {
        uchar cmd = workspace_pool[base + ip];
        switch (cmd) {
            case 43: workspace_pool[base + head0]++; break;        // +
            case 45: workspace_pool[base + head0]--; break;        // -
            case 60: head0 = (head0 == 0) ? totalLen - 1 : head0 - 1; break; // <
            case 62: head0 = (head0 + 1) % totalLen; break;       // >
            case 123: head1 = (head1 == 0) ? totalLen - 1 : head1 - 1; break; // {
            case 125: head1 = (head1 + 1) % totalLen; break;      // }
            case 46: workspace_pool[base + head1] = workspace_pool[base + head0]; break; // .
            case 44: workspace_pool[base + head0] = workspace_pool[base + head1]; break; // ,
            case 91: // [
                if (workspace_pool[base + head0] == 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip < totalLen - 1) {
                        ip++;
                        if (workspace_pool[base + ip] == 91) depth++;
                        if (workspace_pool[base + ip] == 93) depth--;
                    }
                    if (depth > 0) ip = saved_ip; // unmatched: treat as no-op
                }
                break;
            case 93: // ]
                if (workspace_pool[base + head0] != 0) {
                    uint saved_ip = ip;
                    int depth = 1;
                    while (depth > 0 && ip > 0) {
                        ip--;
                        if (workspace_pool[base + ip] == 93) depth++;
                        if (workspace_pool[base + ip] == 91) depth--;
                    }
                    if (depth > 0) ip = saved_ip; // unmatched: treat as no-op
                }
                break;
            default: break; // no-op
        }
        ip = (ip + 1) % totalLen;
    }

    // 5. Write back
    for (uint i = 0; i < tapeLength; i++) {
        soup[idxA * tapeLength + i] = workspace_pool[base + i];
        soup[idxB * tapeLength + i] = workspace_pool[base + tapeLength + i];
    }

    // 6. Store RNG state
    seeds[id] = seed;
}
```

**Thread dispatch**: `interactionsPerFrame` threads, dispatched as 1D grid. Threadgroup size = 64 (constrained by threadgroup memory: 64 threads × 128 bytes = 8 KB, well within Metal's 32 KB threadgroup limit).

**Race conditions**: Two threads could pick overlapping tapes. This is acceptable — the paper doesn't require deterministic ordering, and rare overwrites add to the stochastic dynamics. No locks needed.

## Visualization

### Aesthetic

**Swiss railway table on dark theme**: strict, minimal, high-contrast.

- Background: `#0A0A0A`
- Accent bar: `#E00000` (SBB red) — thin top bar with stats
- Text: SF Mono, uppercase labels, `#666` for labels, `#FFF` for values
- Data colors: bright primaries against black — high saturation, varied hue
- No gradients, no shadows, no rounded corners beyond 2px

### Layout (single window, resizable)

```
┌─────────────────────────────────────────────────────────────┐
│ BFF SOUP    GEN 12,847  POP 1.5B  ENTROPY ▼6.21  COMP 0.73 │  ← red accent bar
├───────────────────────────────────────┬─────────────────────┤
│                                       │ MAP (hierarchical)  │
│                                       │ 1px = N programs    │
│                                       │ entropy-colored     │
│         Main Viewport                 │ [viewport rect]     │
│         (continuous zoom)             │                     │
│                                       ├─────────────────────┤
│         scroll to zoom                │ ENTROPY RANKING     │
│         drag to pan                   │ #894,201  2.1 ████  │
│         breadcrumb: ALL > R > B       │ #112,043  2.4 ███   │
│                                       │ #7.8M     2.9 ██    │
│                                       │ ...                 │
│                                       ├─────────────────────┤
│                                       │ ENTROPY / GEN       │
│                                       │ ▁▂▃▅▇█▇▅ (graph)   │
│                                       ├─────────────────────┤
│                                       │ BFF INSTR FREQ      │
│                                       │ + - < > { } . , [ ] │
├───────────────────────────────────────┤ (histogram)         │
│ TAPE #894,201  H0=23 H1=87 IP=41     ├─────────────────────┤
│ ████████████████████████████████████  │ COMPRESSION         │
│ (64 bytes, BFF instructions in green) │ ████████░░ 0.73     │
└───────────────────────────────────────┴─────────────────────┘
```

### Continuous Zoom (Google Maps model)

The main viewport has 5 logical zoom levels, smoothly interpolated:

| Level | What each pixel represents | Coloring |
|-------|---------------------------|----------|
| L1 (fully zoomed out) | Block of ~60K programs | Average entropy of block (blue=high/noise, red=low/structure) |
| L2 | Block of ~1K programs | Average entropy |
| L3 | Block of ~16 programs | Dominant byte class |
| L4 | Single program | Hash of 64-byte tape → color |
| L5 (fully zoomed in) | Single byte of a program | Raw byte value → hue (0-255 mapped to color wheel) |

**Navigation**:
- Scroll wheel: zoom in/out (smooth interpolation between levels)
- Click + drag: pan
- Breadcrumb bar at top of viewport shows current position: `ALL > Region [12,8] > Block [1024, 892]`
- Click any entry in the entropy ranking to jump directly to that program at L5

### Mini-Map

Always visible in the right sidebar. Shows the entire soup at L1 aggregation. A white rectangle indicates the current viewport bounds. Click anywhere on the mini-map to navigate there.

At 1.7B programs with a 256×256 pixel mini-map: each pixel represents ~26,000 programs (1.7B / 65,536). Colored by average entropy of that block.

### Tape Inspector

Bottom strip showing the selected program's raw 64 bytes. Each byte rendered as a colored cell. BFF instruction bytes highlighted in green. Shows head0, head1, and IP positions from the last execution.

### Entropy Ranking Panel

Sorted list of the lowest-entropy programs in the soup (most structured = most likely replicators). Updated periodically by the EntropyTracker. Each entry shows:
- Program index
- Shannon entropy value
- Color-coded bar

Click to navigate the main viewport to that program. Each entry shows the generation it was last measured at; stale entries (>100 generations old) are dimmed and periodically re-validated.

## EntropyTracker

Runs on CPU, periodically (every N generations, configurable):

1. **Sampling**: Reads a random sample of programs from the shared buffer (e.g., 10,000 programs).
2. **Per-program entropy**: Shannon entropy of each sampled tape's byte distribution.
3. **Global entropy**: Average across all sampled programs.
4. **Compression ratio**: Compress the sampled bytes with zlib, report `compressed_size / raw_size`.
5. **Entropy ranking**: Maintain a sorted list of the K lowest-entropy programs seen, with their buffer indices.
6. **BFF instruction frequency**: Count occurrences of each of the 10 BFF command bytes across the sample.

All stats are published to the UI for display in the sidebar panels.

**Emergence detection heuristic**: When global entropy drops below a threshold (e.g., from ~8.0 toward ~6.0), flag it in the stats bar. This indicates structured patterns (potential replicators) are displacing noise.

## Performance Considerations

### Bandwidth Budget

Each pair interaction reads 128 bytes and writes 128 bytes = 256 bytes total. The M4 Max provides ~546 GB/s memory bandwidth. At 60fps, the per-frame budget is ~9 GB.

**Auto-tuned `interactionsPerFrame`**: 9 GB / 256 bytes = ~35 million interactions per frame at 60fps. This is the default — the engine measures actual frame time and adjusts up or down to maintain ~60fps. At 1.7B population, this means each program participates in an interaction roughly every 24 frames (~0.4 seconds at 60fps), which is plenty fast for observing emergence.

For smaller populations (e.g., 131K for testing), the bandwidth budget is trivially sufficient and we can process `population / 2` interactions per frame (every program interacts every frame).

### GPU Dispatch

The BFF interpreter is branch-heavy (switch on 10 commands + bracket scanning). GPU SIMD lanes will diverge, reducing efficiency. However, each thread is fully independent. Threadgroup size of 64 keeps threadgroup memory usage at 8 KB (64 × 128 bytes), leaving headroom for GPU occupancy.

### Frame Pacing & Synchronization

Use `MTKView` with delegate pattern for frame pacing. Triple-buffer with a `DispatchSemaphore(value: 3)` to limit in-flight frames:

1. Wait on semaphore at frame start.
2. Encode compute pass (BFF kernel).
3. Encode render pass (visualization).
4. Add completion handler that signals semaphore.
5. Commit command buffer.

Metal guarantees compute dispatches complete before subsequent render passes within a single command buffer, so no explicit fence is needed between compute and render.

### EntropyTracker Synchronization

The tracker runs on CPU and reads the shared soup buffer. To avoid data races with GPU writes, the tracker runs **inside the command buffer completion handler** — it only reads the buffer after the GPU has finished writing. It samples 10K random programs, computes stats, and publishes results to the UI via main thread dispatch.

### Visualization Precomputation

The continuous zoom at L1-L3 cannot compute per-block entropy in the fragment shader (too expensive). Instead, a separate **stats compute kernel** runs periodically (every ~60 frames) and builds a hierarchical summary buffer:

- **L1 summary**: Grid of ~256×256 blocks, each storing average entropy of its ~26K programs. ~65K entries × 4 bytes = 256 KB.
- **L2 summary**: Grid of ~1024×1024 blocks, each storing average entropy of ~1.6K programs. ~1M entries × 4 bytes = 4 MB.
- **L3 summary**: Not precomputed — at this zoom level the fragment shader reads individual programs directly (only ~256 visible at once).

The fragment shader reads from the appropriate summary buffer based on zoom level, interpolating between levels during smooth zoom transitions.

### Visualization Cost

At L1-L2: fragment shader reads from the small summary buffers — negligible. At L4-L5: reads at most a few thousand bytes from the main soup buffer. The visualization is never a bottleneck.

## What's Deferred

- Multi-display / dual-window mode
- Save/load snapshots
- Play/pause/speed controls
- Seed programs / manual injection
- Audio feedback
- Network-distributed soup across multiple machines
