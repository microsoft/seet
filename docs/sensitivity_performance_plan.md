# SEET Sensitivity Analysis: Performance Optimization Plan

## Problem

The sensitivity analysis app takes ~30 minutes per run. All computation is
sequential — no parallelism, no GPU, no batching. This document outlines a
tiered optimization plan.

## Current Architecture

```
for each SCENE SAMPLE (N samples):                    # SEQUENTIAL
  for each SUBSYSTEM (2 eyes):                         # SEQUENTIAL
    compute_d_optim_d_data()  [shape, 9 gaze angles]   # SEQUENTIAL
    for each POSE GAZE ANGLE (5x4 = 20):               # SEQUENTIAL
      compute_d_optim_d_data()  [pose]                  # SEQUENTIAL
        -> generate_all_glints_inCornea (4 LEDs)         # SEQUENTIAL per LED
        -> generate_refracted_pupil_inCornea (30 pts)    # SEQUENTIAL per point
          -> compute_refraction_point_inEllipsoid()       # 10 fixed-point iters
            -> project_on_surface_inEllipsoid()            # 6th-degree poly solve
```

**Per sample:** 42 derivative computations x 34 refraction solves x 10 iterations
= ~14,280 polynomial projections.

**For N=50 samples:** ~714,000 polynomial projections, all sequential on CPU.

## Bottleneck Breakdown

| Component | % of Time | Location |
|-----------|-----------|----------|
| Iterative refraction/reflection solver | ~60-70% | `primitives/ellipsoid.py` (L1286, L1633) |
| Autograd Jacobian computation | ~20-25% | `core/numeric.py` `compute_auto_jacobian` |
| Scene construction & eye rotation | ~5-10% | `sampler/scene_sampler.py` |

## Optimization Tiers

### Tier A: Parallelize across scene samples ← START HERE

**Rationale:** Each scene sample is fully independent. No shared mutable state
between samples. This is an embarrassingly parallel workload.

**Approach:**
- Use `concurrent.futures.ProcessPoolExecutor` or `torch.multiprocessing`
- Worker function processes one scene sample end-to-end
- Collect results after all workers complete
- On 8-core machine: ~8x speedup (30 min → ~4 min)

**Scope of changes:**
- `sensitivity_analysis_app_utils.py`: refactor `generate_data_for_sensitivity_analysis`
  to split sample processing into a worker function
- Yield/progress reporting needs adaptation (collect results post-hoc)
- No changes to core math or forward model

**Risk:** Low. Samples are independent. Main concern is pickling of scene
objects across processes — may need `torch.multiprocessing` with `spawn` start
method and careful serialization.

**Estimated effort:** 1-2 days

---

### Tier B: Batch refraction/reflection solves

**Rationale:** The inner loops (`for LED in LEDs`, `for pupil_pt in pupil_points`)
process one point at a time through the same iterative solver. These can be
batched into tensor operations.

**Approach:**
- Rewrite `compute_refraction_point_inEllipsoid` to accept `(N, 3)` batch input
- Rewrite `compute_reflection_point_inEllipsoid` similarly
- Vectorize `project_on_surface_inEllipsoid` for batch polynomial solves
- Update `generate_all_glints_inCornea` and `generate_refracted_pupil_inCornea`
  to use batched calls

**Impact:** ~10x within each sample (34 sequential calls → 2 batched calls)

**Risk:** Medium. Must preserve autograd graph for batched operations. The custom
backward methods need updating for batch dimensions.

**Estimated effort:** 3-5 days

---

### Tier C: GPU acceleration

**Rationale:** Once operations are batched (Tier B), moving them to GPU gives
massive parallelism. PyTorch tensors already support `.cuda()`.

**Approach:**
- Add device parameter threading through scene construction
- Move tensors to GPU before forward model calls
- Batch polynomial eigenvalue solves via `torch.linalg.eig` on GPU

**Impact:** 10-50x additional speedup on GPU hardware

**Risk:** Medium-high. Requires GPU availability. The custom autograd functions
need GPU-compatible implementations. Scene graph serialization to GPU may need
refactoring.

**Estimated effort:** 1-2 weeks

---

### Tier D: Analytical Jacobians

**Rationale:** Current Jacobian computation uses `torch.autograd` — for an
(m x n) Jacobian, this requires m backward passes. Analytical Jacobians can
be computed in one pass.

**Impact:** ~5x reduction in derivative computation time

**Risk:** High. Math-intensive, error-prone.

**Estimated effort:** 2+ weeks

---

### Tier E: Lookup table for refraction

**Rationale:** For a fixed cornea geometry, the refraction point is a
deterministic function of (origin_direction, destination). This can be
pre-computed on a grid and interpolated.

**Impact:** 100x for repeated evaluations on same eye geometry

**Risk:** Approximation error. Grid resolution trade-off.

**Estimated effort:** 1-2 weeks

---

## Expected Cumulative Speedup

| After Tier | Time | Speedup |
|-----------|------|---------|
| Current | 30 min | 1x |
| A (parallel samples) | ~4 min | ~8x |
| A + B (batched solves) | <1 min | ~50x |
| A + B + C (GPU) | seconds | ~500x |

## Implementation Order

1. **Tier A** (this PR) — parallel scene samples
2. **Tier B** — batch inner loops (separate PR)
3. **Tier C** — GPU support (separate PR, depends on B)
4. **Tier D/E** — as needed for further gains
