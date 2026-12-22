# Central flow in O(k) gradients

Notes as of 2026-12-20. Runs: `results/cifar4_3k/` (CNN width 12, 3000 examples, full batch, lr 0.1, edge = 20). Goal: the central flow from O(k) gradients (2k + O(1) preferred) that survives low precision (tf32, bf16).

## Status

- **Staggered flow works in fp32 and tf32**: 2k+1 gradients, 1 substep, MAGIC matches retraining. bf16 is rough.
- **Edge flow (shared cap, GD on the SDCP instead of a solve) works with an EMA of the force**: `edge_flow/k_exact_hvp/force_ema0.9_from600` is clean to step 1550; `edge_flow/o_pairs_force_ema0.9` (pairs only) is stable but rough in steps 200–600.
- **Every flow without an EMA goes unstable between steps 600 and 900** (1 substep). Exact HVP or finite differences, power iteration or LOBPCG, any SDCP preconditioner: same failure. An EMA of $\nabla C$ (staggered) or of the force (edge) is the only thing that removes it at 1 substep.
- **Why (2026-12-20, section "The instability")**: a feedback loop between the params and the tilt of the tracked eigenvectors, through the third derivative. A 3-block linear model of it reproduces the unstable multiplier of the full step; the EMA cuts the loop's gain.
- **Open:** the EMA of $\nabla C$ at low precision (section "Precision"), fewer gradients (k+1), why `o_pairs` is rough early.

## What is in the code (`StaggeredFlowState`)

Step: $w \leftarrow w - \rho\,(g + \tfrac12 \sum_i x_i \nabla C_{ii})$, $C_{ii} = u_i^T H u_i$, $x$ = oscillation variances.

- **Probes** at $w$ and $w \pm o_i\,u_i$, $o_i = \max(\sigma_i,\ 0.5\,lr\,|\text{last update}|)$ since 2026-12-22 (untested on cifar4_3k; the runs below used a fixed EPS): $H u_i$ by first differences, $\nabla C_{ii} = (g^+ + g^- - 2g)/o_i^2$.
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

## Edge flow (`EdgeFlowState`)

k eigenvectors at one shared cap + 1 spare, full covariance $X$, no solve. Settings of all runs: $\alpha = 0.5$, $\beta = 1$.

- **Probes** $w \pm s_i$ ($s_i$ = columns of a square root of $X$; `UNIT_PROBES`) and the centre: sum of $(g^+ + g^-)/2 - g$ = the force $\tfrac12\nabla\langle H, X\rangle$ (one step lagged), differences give $H U$. $2(k+1)+1$ gradients.
- **Covariance**: projected GD on the SDCP objective, $G = \text{cap} - (C + \Delta C)$, $X \leftarrow X - \tfrac{\alpha\,lr}{2}(XG + GX)$, eigenvalues clamped at floor$^2$.
- **Step**: $g$ + EMA (0.9) of the force, Newton on the span of the eigenvectors.
- **The force EMA is a cruder version of the staggered flow's EMA of each $\nabla C_{ii}$**: it also averages $X$, which the SDCP GD does not know about.
- **$X$ and its update are not in the loop of the instability**: the preconditioner ($X G + G X$, plain GD, sandwich, square-root factor), $\alpha$, EMAs of $G$, extrapolating $C$ or not: none moves the onset.

## Run index (cifar4_3k)

Onset = first step where the loss rises on 3 of 10 steps. "Clean" = loss never rises. All 1 substep unless noted.

| run | what | result |
|---|---|---|
| `staggered_flow/full_model` | staggered, several substeps, no EMA | clean, 3600 substeps |
| `staggered_flow_sub1/model_{1e-2,3e-3}` | staggered, no EMA | onset 885 (both EPS) |
| `staggered_flow_sub1_sigma` | same, probes at $\pm\sigma_i u_i$ | onset 444 |
| `staggered_flow_ema/model_fp32` | staggered + EMA 0.9 of $\nabla C_{ii}$ | clean, 1500 |
| `exact_flow/full_model` | removed `exactflow` optimizer (LOBPCG eigenvectors as described, code not checked) | onset 836 |
| `exact_flow/full_model_2_substeps` | same, 2 substeps | clean, 2000 |
| `edge_flow/a_base/full_model_no_force_ema` | edge, pairs, no EMA | onset 593 |
| `edge_flow/k_exact_hvp/full_model` | edge, exact $HU$, no EMA | onset 712 |
| `edge_flow/k_exact_hvp/force_ema0.9_from600` | same + force EMA from its step 600 | clean to 1550, 3rd eigenvalue joins at 1214 |
| `edge_flow/k_exact_hvp/update_ema0.9_from600` | EMA of the whole update | onset 767 |
| `edge_flow/k_exact_hvp/no_extrapolation_from650` | $G$ without $\Delta C$ | onset 728 |
| `edge_flow_ema/e_force_ema/full_model_alpha{0.5,0.25}` | pairs ($\sqrt k$ probes) + force EMA 0.9 | rough 840–1000 (9–19% rises), then clean to 1500 |
| `edge_flow/f_force_ema0.95` | force EMA 0.95 | onset 981 |
| `edge_flow/o_pairs_force_ema0.9` | pairs, unit probes, force EMA 0.9 | 5–12% rises in 200–600, none in 600–900 (stopped at 900) |
| `edge_flow/i_staggered_ratio_ema0.9_unit` | staggered caps, force = EMA(pair force) × $\sigma_i^2$ / EMA($\sigma_i^2$) | clean to 1000 |
| `edge_flow/h_staggered_ratio_ema0.9` | same, $\sqrt k$ probes | onset 988 |
| `edge_flow_ema/{a_update_ema, b_sdcp_ema, f_std_gd, j_diagonal}`, `edge_flow/{d_antimomentum, e_secant}` | EMAs of other things, other preconditioners, anti-momentum, secant Newton | no help (onset ≤ 606 or rough throughout) |
| `edge_flow/{l_simplex, n_simplex_paired, n_v2_simplex_paired_hold}` | k+1 simplex probes | rough from step ~135–180 |
| `edge_flow/m_half_probes`, `edge_flow_ema/h_sandwich` | third-order-free $H s_i$; sandwich step | clean, but stopped at 500 / 600 |

Step Jacobians (Arnoldi on the full state): `edge_flow/b_analysis/step_jacobian_550.pt` (pairs, no EMA: $0.415 \pm 1.087i$), `.../step_jacobian_ema0.95_800.pt` ($0.926 \pm 0.425i$ and $1.027 \pm 0.052i$), `edge_flow/k_exact_hvp/step_jacobian_700.pt` ($0.246 \pm 1.229i$). Logs: `$LAB_WORK/gpu/logs/step_jacobian*`.

## The instability

**Facts.**

- Trajectories without an EMA are nearly identical until the onset. $\sigma$ (0.078, 0.045), the spare's curvature (15.2 → 15.5) and the force barely change from step 400 to 700: nothing visible crosses a threshold.
- The unstable mode is a complex pair, period 4.6–5.2, growth ×1.16–1.25 per step. With the force EMA the leftover modes are slow (period 15 and ~120) and grow 2–3% per step.
- In the step-700 eigenvector, $\delta u_i$ is off the tracked span (0.349 of 0.349; 0.01 toward the spare), $|\delta w| = 0.04$ with curvature 6 and no overlap with the eigenvectors, $\delta\sigma$ is 1–2% of $\sigma$. So: not a rotation inside the span, not the spare, not $X$.
- 2 substeps remove it with no EMA, with exact eigenvectors too.

**Model.** $T_a = \partial H/\partial w$ along the oscillating direction $s_a$ (variance $x_a$), $P$ = projector off the span. Small displacement $\delta w$ of the params and tilt $\delta u_a$ of each direction:

$\delta u_a' = P\,(H\,\delta u_a + T_a\,\delta w)/\lambda_a$ (one power iteration sees the changed Hessian)

$\delta w' = P\,(\delta w - \rho\,(H\,\delta w + \sum_a x_a\,T_a\,\delta u_a))$ (the force $\tfrac12 x_a \nabla^3 L[u_a, u_a]$ changes by $x_a T_a \delta u_a$)

- A tilt toward a bulk direction changes the force, the force moves the params, the moved params tilt the eigenvector one step later. In the limit of exact eigenvectors, $\delta u_a = (\lambda_a - H)^{+} T_a \delta w$ and the loop is the level-repulsion part of $\tfrac12 x_a \nabla^2\lambda_a$ in the effective Hessian, $x_a T_a(\lambda_a - H)^+ T_a$: positive, spread over the whole bulk.
- Per bulk direction (curvature $m$, $\mu = 1 - \rho m$, $r = \lambda_j/\lambda_a$, loop gain $K = \rho\,x_a (u_j^T T_a v)^2/\lambda_a$): tracked eigenvectors give multipliers of squared modulus $r\mu + K$ (complex, period 4–6); exact eigenvectors give $z = \mu - K/(1-r)$ (real, period 2). Either way a step-size instability, hence 2 substeps fix it.

**Checks** (`edge_flow/k_exact_hvp` checkpoints, Arnoldi on the model, $T_a$ by central differences of HVPs; logs `$LAB_WORK/gpu/logs/loop_model_*`):

| | top complex pair | modulus |
|---|---|---|
| full step Jacobian, step 700 | $0.246 \pm 1.229i$ | 1.254 |
| model, step 700 | $0.258 \pm 1.250i$ | 1.277 |
| model without the fourth-derivative term $\tfrac12 x_a \nabla^4L[u_a,u_a]$ | $0.374 \pm 1.238i$ | 1.293 |
| model, step 500 | $0.355 \pm 0.762i$ | 0.840 |
| model + force EMA 0.9, step 700 | pair gone, nothing above 1 (24 Arnoldi iterations) | 1.000 |

- So the mode exists long before the onset and its gain grows slowly (0.84 at 500, 1.28 at 700); the fourth derivative is not the cause (it damps slightly).
- 73% of the step-700 mode is the tilt of the direction with the smaller variance and the larger $|\nabla C|$ (0.0020, 147 vs 0.0061, 55).

**Why the EMA works.** It is a low-pass filter inside this loop: at period 5 an EMA of 0.9 passes 9% of the force's change. Scalar model (critical $K$; `scalar.py`): at $\mu = 0.5$, $r = 0$: 1.0 without, 5.5 with EMA 0.9, 10.5 with 0.95; the onset moves to period 8–16, as measured.

- Averaging the force or each $\nabla C_{ii}$ filters the same loop. $\nabla C_{ii}$ is better only because $X$ stays unfiltered for the solve.
- An EMA of the whole update also filters the restoring term $H\,\delta w$: critical $K$ never above the unfiltered one (1.0, down to 0.1 for slow bulk directions). Matches `update_ema0.9_from600`.
- The EMA gains little for bulk directions close to the edge and nearly flat ($\mu = 0.9$, $r = 0.8$: critical $K$ 0.28 → 0.15). Candidate for what is left with the EMA (slow modes at step 800, `f_force_ema0.95` onset 981); not checked.

**Not explained.** Why the gain grows (which of $T_a$, the bulk spectrum, $x_a$); the early roughness of `o_pairs_force_ema0.9`; the residual slow modes with the EMA.

**Other fixes the model suggests (untested).** Anything that filters tilt → force: a damped power iteration for the probe directions only ($\bar u \leftarrow \beta\bar u + (1-\beta) H\bar u/\lambda$, same loop transfer function as the force EMA at $r = 0$, no averaged gradients); or an implicit step along the top directions of $\sum_a x_a T_a P T_a$.

## Precision

- **Terms of a probe at $\pm\sigma_i u_i$ are the same size**: $|g|$ 0.19–0.31, $|H s|$ 0.9–1.5, $|\tfrac12\sigma^2\nabla C|$ 0.14–0.21 (steps 300, 600). Error of the second difference vs float64: fp32 4e-6, tf32 2e-3, bf16 4–10%; the summed force in bf16: 6%, cosine 0.998. (`probe_terms` log.)
- **So the division is harmless at $\sigma$ probes and harmful at fixed EPS**: $x_i \cdot$ noise$/\text{EPS}^2$ amplifies the gradient noise by $\sigma_i^2/\text{EPS}^2$ = 50 at EPS 1e-2, 5 at 3e-2 ($\sigma$ = 0.07). Fits the staggered table (tf32 better at 3e-2, bf16 bad at 3e-2).
- **The spare's probe is the bad one**: its offset is the floor (0.01), second difference off by 55–120% in bf16. It must not enter the force.
- **EMA of $\nabla C$ without dividing by one step's $\sigma^2$** (`RATIO`): $\nabla C_{ii} \approx 2\,\text{EMA}(d_i)/\text{EMA}(\sigma_i^2)$ with $d_i = (g^+ + g^-)/2 - g$; force = $\tfrac12\sigma_i^2$ now × that. Only additions of gradients; clean in fp32 with staggered caps (`i_staggered_ratio_ema0.9_unit`). bf16 from its step-500 checkpoint (`.../bf16_from500`, only steps 500–550 so far): loss never rises, Ritz values 19.88 / 18.78 against caps 20 / 19 (fp32: 20.01 / 18.98), jitter 0.075 (fp32: 2e-4), the averaged force 4.5× steadier than one step's. Too short to call.
- **Shared cap**: the force only needs $\nabla C_{aa}$ in the eigenbasis of $X$ ($\tfrac12\sum_a x_a \nabla C_{aa}$), so the same ratio EMA applies per eigen-direction of $X$ if that basis turns slowly; otherwise keep the $k(k+1)/2$ vectors $\nabla C_{ab}$ and correct them each step from the $k$ measured $s_j^T(\nabla C)s_j$ (untested).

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

1. Finish `edge_flow/i_staggered_ratio_ema0.9_unit/bf16_from500` (at step 550 of 650, 13 s/step on a T4; resubmitting continues it) and compare with the fp32 run; is the −0.1 to −0.2 offset of the Ritz values a bias of the bf16 curvature measurement?
2. Loop model at steps 300–650: what makes the gain grow. Top eigenvalue of $\sum_a x_a T_a P T_a$ as a cheap monitor.
3. Loop model with the force EMA on a `force_ema` checkpoint near 800–850: are the slow modes the flat, near-edge bulk directions?
4. Damped power iteration for the probe directions, from the step-650 checkpoint of `k_exact_hvp` (no EMA of gradients).
5. Ratio EMA per eigen-direction of $X$ in the shared-cap edge flow, fp32 then bf16.
6. MAGIC vs retraining on the TF32 staggered run.

Diagnostic scripts (one-off, scratchpad `tmp/claude-549124130/s/461289973374/scratchpad/`): `loop_model.py` (the model's spectrum at a checkpoint), `mode.py` (splits a saved Jacobian eigenvector by state group), `scalar.py` (critical gains), `index.py` (the run table).
