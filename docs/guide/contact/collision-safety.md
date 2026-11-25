# Collision safety and diagnostics

Contact evaluation and step bounds consume packed xyz surface-position vectors.
Broad-phase candidates must cover every permitted overlap; CCD then bounds
motion along a search direction. The [barrier page](barrier.md) defines the
activation width and minimum separation.

`options.min_distance` affects both the barrier definition and CCD clearance.
It is not a CCD-only thickness parameter; an independent CCD clearance is not
currently exposed. A caller migrating a CCD-only thickness must account for
this distinction instead of copying a nonzero value directly into `min_distance`.

## Broad phase and collision-safe steps

`contact.SpatialHash()` selects an automatic cell width from primitive AABB
extents; a finite positive explicit width is also accepted. Static/swept bounds
are inflated and outward-rounded. Native C++ custom backends implement
`BroadPhase::detect(query) const` and must return every allowed overlapping pair.
Extra pairs, duplicates, and arbitrary ordering are accepted and filtered;
missing pairs violate the collision-safety contract. Backends must support
concurrent queries without retaining query storage. Python can select bound
backends but cannot override one with a Python implementation.

The hash validates bounds and limits cell records to $2^{20}$. Long overlapping
boxes and dense cells can still have quadratic pair work; no pair-work-triggered
fallback is provided. Box construction/active-set narrowphase contain serial work.
Local contact, projection, assembly, and surface CCD use TBB. Native assembly
orders contributions deterministically across thread counts.

`max_feasible_step` uses swept candidates and additive conservative advancement.
`ccd_tolerance` is a **time-increment** stopping tolerance, and
`ccd_max_iterations` limits work per pair. On exhaustion/stalling the algorithm
returns the last conservative bound.

With optional [primitive-group multipliers](pair-weights.md), CCD skips
zero-multiplier original candidates. Every positive multiplier enforces the same
clearance, regardless of magnitude. The initial whole-surface intersection check
still inspects all primitives; the resulting step only protects enabled pairs.

## Validity, diagnostics, and optional backend

The surface must be nonempty, have nondegenerate unique triangles, and use every
vertex. Start from a feasible nonintersecting state. `eval` rejects active
separations at/below `min_distance`. The step method additionally checks initial edge–face
intersections. Shared-vertex primitives are excluded. Degenerate trial triangles
are rejected.

`num_active_pairs(p)` counts merged active self-contact stencils. `min_active_distance(p)` returns the smallest distance $d$ among them,
or positive infinity if none are active. It does not subtract `min_distance`.
Here $d_{\min}$ denotes `options.min_distance` and $\hat d$ denotes `options.dhat`.
The feasible active interval is $d_{\min}<d<d_{\min}+\hat d$, equivalently
$0<d-d_{\min}<\hat d$. Use mapped surface positions rather than volume
displacement for these methods.

`contact_snapshot(p)` returns an owned copy of **all merged active assembly
records** and all current surface positions. It exposes stencil types, vertex
IDs, unsquared distances, merged area/group weights and mollifiers.
Python arrays are read-only and `types` is a tuple; C++ returns an owned value.
Queries do not update the Hessian pattern. Mollified EE keeps all four support
vertices, including when its closest feature is VV or VE or its mollifier is
zero. Weights exclude stiffness, physical normalization and mollifiers. Records have no persistent row
IDs and need not share ordering across backends. See the
[snapshot example and plot](../../examples/contact/contact-snapshot.md) for
field shapes, full export and visualization. This diagnostic is not a
collision-freedom certificate or a force/pressure output.

`IPCTKContactEnergy` / `IPCTKContactOptions` are separate optional bindings,
enabled with `LITEPGO_WITH_IPC_TOOLKIT=ON` and linked in C++ with
`litepgo::contact_ipctk`. The Toolkit backend tests edge–edge and face–vertex pairs during swept
BVH traversal, discarding zero-weight pairs before narrow phase and reducing
the remaining times of impact across workers. When a vertex coordinate moves
farther than the largest current bounding-box extent, both the BVH and
Tight-Inclusion CCD first test a prefix spanning at most one activation width.
A clear prefix is doubled from the original start until the full motion is
clear or CCD supplies a conservative bound, rescaled to the original step. Native derivatives contain a vendored subset of analytical
IPC routines with their own retained license; native feature selection remains
independent. Floating-point predicates/ACCD have numerical limits at extreme
scales, grazing contact, and degeneracy. No exact-arithmetic robustness, friction,
or adaptive barrier-stiffness scheme is provided.
