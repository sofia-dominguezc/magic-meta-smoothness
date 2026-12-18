# Central flow in O(k) gradients

Notes as of 2026-12-16. Runs: `results/cifar4_3k/` (CNN width 12, 3000 examples, full batch, lr 0.1, edge = 20).

## Status

- **Staggered flow works in fp32**: 2k+1 gradients, 1 substep, no oscillations, and MAGIC through it matches retraining.
- **TF32 is fine, bf16 is not.** The $1/\text{EPS}^2$ in $\nabla C_{ii}$ is what breaks.
- **One eigenvector in 2 gradients works** (`EdgeFlowState`, 2026-12-18, `edge_flow/`): probes at $w \pm \sigma u$, no solve. Gradient descent on the SDCP objective, $x \leftarrow x\,(1 + \alpha\,lr\,(C + \Delta C - \text{cap}))$. $\alpha$ needs some tuning: it has to be small enough (0.5 worked, 1 did not).
- **Open:** a solve without that division (feedback solve below, untested), and fewer gradients (k+1).

## What is in the code (`StaggeredFlowState`)

Step: $w \leftarrow w - \rho\,(g + \tfrac12 \sum_i x_i \nabla C_{ii})$, $C_{ii} = u_i^T H u_i$, $x$ = oscillation variances.

- **Probes** at $w$ and $w \pm \text{EPS}\,u_i$ (fixed EPS): $H u_i$ by first differences, $\nabla C_{ii} = (g^+ + g^- - 2g)/\text{EPS}^2$.
- **Staggered caps** $2(1 - 0.05\,i)/lr$: distinct eigenvalues, so $X$ is diagonal and no pair gradients are needed. Price: a small bias (loss 0.7519 vs 0.7497 at step 900, k = 2).
- **Newton step along $u_i$** (scale by $1/\max(\rho\lambda_i, 1)$): 1 substep. The Euler step hops across the valley every step. The runs below used the exact step, $(1 - e^{-\rho\lambda_i})/(\rho\lambda_i)$; switched to Newton on 2026-12-16, not rerun.
- **EMA (0.9) of each $\nabla C_{ii}$**, used in both the solve and the step. This is what removed the last oscillations (table below).
- **Adaptive k**: start with 1 eigenvector, add one (random, then Gram-Schmidt) once the last one oscillates.
- **Eigenvectors**: one power iteration per step (Gram-Schmidt of the $H u_i$), no eigensolver.
- **Solve**: diagonal SDCP, support by Murty's pivoting (was $2^k$ enumeration in the runs below).

Tried and dropped:

- Probes at $\pm\sigma_i u_i$ instead of fixed EPS (`staggered_flow_sub1_sigma`): loss rises on 24% of steps. Relevant to the feedback solve, which needs these probes.
- Feedback rule on the oscillation vectors with no solve: orbits the edge (loss rises on 15–50% of steps).
- Stored pairs with one shared threshold (`FastFlowState`, removed): not clean at 3 eigenvectors (`fast_flow/3_eigs`, loss rises on 25% of steps).

## Results

`staggered_flow_ema/model_*`, 1500 steps, 3–4 eigenvectors on their caps by the end. Cap error = mean |sharpness − cap| while oscillating; jitter = mean step-to-step change of the sharpness.

| run | EPS | loss rises (% of steps) | cap error | jitter | final loss |
|---|---|---|---|---|---|
| fp32, no EMA (`staggered_flow_sub1`) | 1e-2 or 3e-3 | 11 | 0.05–0.23 | 0.07–0.46 | (1200 steps) |
| fp32 | 1e-2 | 0.1 | 0.006–0.014 | 0.002–0.004 | 0.6688 |
| tf32 | 1e-2 | 0.9 | 0.02–0.03 | 0.03 | 0.6688 |
| tf32 | 3e-2 | 0.1 | 0.005–0.017 | 0.01 | 0.6689 |
| bf16 | 3e-2 | 18 | 0.07–0.21 | 0.10–0.23 | 0.6691 |
| GD (`gd_vs_staggered/lr0.1`) | – | 47 | – | – | 0.7373 |

- **Meta-smooth (fp32):** MAGIC vs 10 retrainings with 1% of the examples dropped, one test example: CCC 0.97, Spearman 1.0, slope 0.92. The backward stays bounded (cotangent norm 2–30 over 1500 steps); through GD at the same lr it goes to NaN. TF32 and bf16 not evaluated with MAGIC yet.
- **TF32:** 10x the fp32 jitter at EPS 1e-2, 3x at 3e-2. Same loss either way.
- **bf16:** the loss still lands in the same place, but the trajectory is as rough as without the EMA.
- **Not understood:** single-step error of the update vs autodiff (`staggered_flow/fd_error`, fp32, step 900) is 2% at EPS 3e-3, 19% at 1e-2 and over 100% at 3e-2, yet 3e-2 trains cleanly. The large-EPS error is a smooth bias and the solve is self-consistent with it, which may be why.
- **The $\nabla C_{ii}$ are not near-orthogonal** (`staggered_flow_sub1/lag`): |cosine| about 0.3 between 1 and 2, 0.5–0.8 between 2 and 3.

## The diagonal problem

$x \ge 0$, $s = a + Bx \ge 0$, $x_i s_i = 0$, with $a_i = \text{cap}_i - C_i + \rho\langle\nabla C_{ii}, g\rangle$ and $B_{ij} = \tfrac{\rho}{2}\langle\nabla C_{ii}, \nabla C_{jj}\rangle$.

- $s$ = cap minus the predicted next curvature. Non-negative least squares on $|g + \tfrac12\sum_i x_i \nabla C_{ii}|^2$; a QP, not an LP.
- On the active set S: $B_{SS}\,x_S = -a_S$.
- $x_i > 0 \Rightarrow$ next curvature = cap; $x_i = 0 \Rightarrow$ next curvature ≤ cap. Not the same as "$x_i = 0$ iff $C_i$ is below its cap" (differs for about a step around a crossing).
- **Solver:** clamping the negatives of the full solve is wrong (they act on the others through $B_{ij}$). Murty's pivoting: flip the lowest index with $x_i < 0$ (in S) or $s_i < 0$ (outside), re-solve. Exact, ≤ 15 solves at k = 8 on random problems. Now in `diagonal_sdcp`. Does not help precision.

## Fixing precision: solve by feedback (untested)

$\epsilon_t = C_t - \text{cap}$, measured from first differences. Its change over a step is minus the gradient of the objective at the $x$ used:

$\epsilon_{t+1} - \epsilon_t = -(\rho\langle\nabla C, g\rangle + B x_t)$

Asking for $\epsilon_{t+1} = 0$:

$x_{t+1} = x_t + \hat B^{-1}(2\epsilon_t - \epsilon_{t-1})$, then $x \ge 0$ by pivoting

- Position + rate. Position alone orbits the edge (the feedback rule that failed); rate alone leaves an offset.
- $\hat B$ is only a step size: fixed point $\epsilon = 0$ for any $\hat B$, stable if the eigenvalues of $\hat B^{-1}B$ are in $(0, 4/3)$. Overestimate it.
- The step: probes at $\pm\sigma_i u_i$ with $\sigma_i^2 = x_i$, so $(g^+ + g^-)/2 - g = \tfrac12 x_i \nabla C_{ii}$ with no division. Forces a one-step lag. Caveat: these probes with the exact solve were the 24% run above (no EMA at the time).

**Choices for $\hat B$:**

1. Diagonal: $\tfrac{\rho}{2}|\nabla C_{ii}|^2$ from the probe norms (noise inflates a norm: safe), × 1.5–2. With the cosines measured above (up to 0.8) the factor has to be near 2, or the diagonal is not enough.
2. Scalar along $x$: $\langle g, \Delta w\rangle$ and $x\cdot\Delta C$ together give $x^T B x$ exactly. Needs the centre gradient.
3. Full matrix: secant pairs (change of $x$, change of drift rate), BFGS. Skip when $x$ barely moved.

**One eigenvector** ($d = \langle\nabla C, g\rangle$, $b = \tfrac{\rho}{2}|\nabla C|^2$): from the last step, $d = -2(\langle g, \Delta w\rangle + \rho|g|^2)/(\rho x)$, $b = -(\Delta C + \rho d)/x$; then $x = \max(0, (\epsilon - \rho d)/b)$. 3 gradients, as the removed `EdgeFlowState` (in git history); the gain is precision only.

**Other levers:**

- Dot products with a noisy $\nabla C$ are far cleaner than the vector (noise averages over the params), except where the same noise meets itself (Gram diagonal, shared centre gradient). Check at bf16.
- k+1 probes on a simplex (zero mean, covariance $x$): the mean gradient is the step direction, the differences give the $H u_i$. k+1 is the minimum (one direction + k products $H u_i$). Loses $g$ and the separate $\nabla C_{ii}$, so $\hat B$ only from secants (or k+2 with the centre).
  - Curvatures biased by $O(\sigma)$ × third derivatives: each settles slightly off its cap. Keep the orientation fixed; alternating the sign makes a period-2 error that $2\epsilon_t - \epsilon_{t-1}$ triples.
  - No per-direction rescaling: a floored offset on a not-yet-oscillating eigenvector leaks $\tfrac12\sigma_{floor}^2\nabla C_{ii}$ into the step. Fix: simplex on the eigenvectors at their caps, a ± pair on the newest one (k+2).

## Parked: one shared threshold

Hard because r equal eigenvalues need the whole block at $(2/lr) I$: r(r+1)/2 conditions, and the eigenbasis of $X$ cannot be read off the measured $C$ (the block is $(2/lr) I$ plus a small residual). Untested ideas:

- **Rotate $X$ from measured drift:** $X_{ij} \leftarrow X_{ij} + M_{ij}/(\rho|\nabla C_{ij}|^2)$, $M_{ij}$ = measured drift of $C_{ij}$. Same recursion and stability range as the feedback solve; the gain $|\nabla C_{ij}|^2$ from one extra gradient per step, or an overestimate.
- **Alternate probe bases:** probes along $(u_1 \pm u_2)/\sqrt2$ give $\nabla C_{12}$; keep stale vectors, run the full `sdcp`. 2k+1 gradients.
- **Controller variants:** PI gains instead of deadbeat (tolerates a worse gain); spare tracked directions.
- **Cutting planes:** only pays from k ≈ 6.
- **Smaller gap** between the staggered caps (less bias); may need a k×k rotation to diagonalise the measured $C$ each step.

## Next

1. MAGIC vs retraining on the TF32 run (is it still meta-smooth?).
2. `gram` / `drift` at bf16 vs float64: is the noise in the dot products or only in the vectors?
3. Feedback solve on one eigenvector (k = 1 staggered flow as the baseline), fp32 then bf16.
4. Feedback solve in the staggered flow with a diagonal $\hat B$ (and the EMA); then simplex probes.
