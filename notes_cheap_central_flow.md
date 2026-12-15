# Central flow in O(k) gradients

Notes as of 2026-12-14. Runs: `results/cifar4_3k/` (CNN width 12, 3000 examples, full batch, lr 0.1, edge = 20).

## Problem

Step: $w \leftarrow w - \rho\,(g + \tfrac12 \sum_{ij} X_{ij} \nabla C_{ij})$, with $C_{ij} = u_i^T H u_j$ on k tracked eigenvectors and $X$ from the SDCP.

- $g$, the $H u_i$, all of $C$ and the diagonal $\nabla C_{ii}$: 2k+1 gradients (central differences along each $u_i$).
- The off-diagonal $\nabla C_{ij}$: k(k-1)/2 more. They are only needed to find $X$.
- Once $X$ is known, the update direction needs only probes along the eigenvectors of $X$.

## What works

- **Finite differences + one power iteration + the full SDCP with pairs.** Matches the central flow (same loss, loss never rises, sharpness on the edge) at 2 substeps. Cost 1 + 2k + k(k-1)/2.
- **Exact step along the tracked eigenvectors.** Scale the step's component along $u_i$ by $(1 - e^{-\rho\lambda_i}) / (\rho\lambda_i)$. With it, 1 substep is as clean as 2 (tested with one eigenvector: loss never rises, sharpness within 0.02 to 0.4 of the edge after onset). Halves the cost of anything that needed 2 substeps.
- **One eigenvector with 3 gradients.** Probes at $w$ and $w \pm \sigma u$ with $\sigma$ the oscillation std (floored at 1e-2), exact scalar solve for the next variance.
- **Stepping with the previous step's variance.** Costs about 10x in sharpness error (0.06 vs 0.005) but nothing oscillates. So the probes can be placed with last step's $X$.
- **Staggered thresholds, k = 2.** Cap eigenvalue $i$ at $2(1 - 0.05\,i)/lr$. Eigenvalues are then distinct, $X$ is diagonal on the eigenvectors, and the SDCP is k scalar constraints from the diagonal $\nabla C_{ii}$ only (2k+1 gradients). Loss never rises, both sharpnesses sit on their caps, plain Gram-Schmidt keeps the eigenvectors. Price: a bias (loss 0.7519 vs 0.7497 at step 900).

## What fails

- **Euler step with 1 substep.** A displacement of the center along $u$ is multiplied by $1 - \rho\lambda$ per step: $-1$ at the edge with 1 substep, $0$ with 2. The params hop across the valley every step (period 2 in sharpness, sigma and gradient norm), whatever the solve. This contaminated every 1-substep run below.
- **No solve, only a feedback rule on the oscillation vectors** ($v \leftarrow v + \rho\,(Hv - \tfrac{2}{lr} v)$). Orbits the edge instead of sitting on it: loss rises on 15–50% of steps, with diagonal, triangular or full covariance, 1 to 3 eigenvectors, up to 4 substeps.
- **Exact solve for the variances, directions from that feedback rule, one shared threshold.** Loss rises on 24–31% of steps. Only run at 1 substep with the Euler step, so not a clean verdict on the diagonal solve itself.

## Why one shared threshold is hard

- Distinct eigenvalues: an off-diagonal change $d$ in $C$ moves them by $d^2/\text{gap}$. Only the k diagonals matter.
- r equal eigenvalues: the same $d$ splits them by $\pm d$. The whole block must stay at $(2/lr) I$: r(r+1)/2 conditions, each with its own gradient.
- In the eigenbasis $q_m$ of $X$ (variances $x_m$) the conditions split:
  - diagonal: the scalar solve above, sets the $x_m$;
  - off-diagonal: $\langle \nabla C_{ij}, v \rangle = 0$ with $v = g + \tfrac12 \sum_m x_m \nabla C_{mm}$, sets the basis.
- So the eigenbasis of $X$ is the one in which moving along the flow creates no off-diagonal curvature. Reading it off the measured $C$ does not work: the block is $(2/lr) I$ plus a small residual, and its eigenvectors are those of the residual alone.

## Ideas

### 1. Staggered thresholds, further

- k = 3; a smaller gap (less bias).
- 1 substep with the exact step.
- Stiffness: eigenvalue error per step $\sim (\Delta C_{ij})^2 / \text{gap}$, so a smaller gap may need a rotation of the basis to diagonalise the measured $C$ each step (free, k×k).
- Crossings: an uncapped eigenvalue passing a lower cap is briefly degenerate.

### 2. Rotate $X$ from the measured change of $C$, not from $\nabla C_{ij}$

One shared threshold, no bias. Keep a full $X$, probe along its eigenvectors, solve the diagonal exactly, and correct each off-diagonal entry of $X$ by a small first-order update. Then `eigh` the k×k $X$ for the next step's probes.

**The update.** $M_{ij}$ = rate at which $C_{ij}$ drifts under the current $X$ (measured: its change over the last step). Adding $X_{ij}$ changes that rate by $-\rho\,|\nabla C_{ij}|^2 X_{ij}$, so

$X_{ij} \leftarrow X_{ij} + M_{ij} / (\rho\,|\nabla C_{ij}|^2)$

(A small rotation $\theta$ of the eigenbasis in the plane (i, j) is $X_{ij} = \theta\,(x_j - x_i)$.)

**What the full SDCP needs, and where it comes from here.**

- $\langle \nabla C_{ii}, \nabla C_{jj} \rangle$, $\langle \nabla C_{ii}, g \rangle$: exact, from the probes.
- $\langle \nabla C_{ij}, g \rangle$, $\langle \nabla C_{ij}, \nabla C_{mm} \rangle$: never computed; together they are the measured drift $M_{ij}$.
- $\langle \nabla C_{mm}, \nabla C_{ij} \rangle$ (an off-diagonal of $X$ acting on the diagonals): not needed, the next step probes in the rotated basis where $X$ is diagonal again.
- $|\nabla C_{ij}|^2$: the gain. The one quantity not measured.
- $\langle \nabla C_{ij}, \nabla C_{kl} \rangle$ for two different pairs: ignored (only for k ≥ 3; stability then is a matrix condition, not worked out).

**Why the gain cannot be avoided.** At the solution $M = 0$, so every term built from $M$ and the rotation alone is second order. What is left at first order is the response of $C_{ij}$ to $X_{ij}$. The measurement gives the direction of the rotation, the gain gives how far.

**Why a rough gain is enough.** $M$ is re-measured exactly every step, so a wrong gain changes the speed of convergence, not the fixed point. As a recursion on the error $\epsilon_t$ of $C_{ij}$, with $\gamma$ = true gain / guess:

$\epsilon_{t+1} = 2(1-\gamma)\epsilon_t - (1-\gamma)\epsilon_{t-1} + (\text{change of the drift in one step})$

Stable for $0 < \gamma < 4/3$, decay $\sqrt{1-\gamma}$: overestimate the gain.

**Where to get the gain**, in the order to try:

1. One extra gradient per step, cycling through the pairs: $|\nabla C_{ij}|^2$ exactly, a few steps stale (harmless for a gain). 2k+2 gradients.
2. An overestimate from the diagonal probes (safety factor × largest $|\nabla C_{mm}|^2$). No extra gradients.
3. From how $C_{ij}$ responded to the last correction. Free, noisy when the correction is small.

**Assumptions.** First order in the step; the drift changes slowly between steps (fails when an eigenvalue first reaches the edge); a gain within the range above.

For one eigenvector the same recursion replaces the exact solve and saves the center gradient (2 gradients instead of 3). The no-solve feedback rule in "What fails" is this recursion without the $\epsilon_t - \epsilon_{t-1}$ term and with the wrong gain.

### 2b. Rotate the probe basis between steps (exact solve, stale vectors)

- Within one step there is no formula for the missing $\nabla C_{ij}$: k probes return k parameter-sized vectors, and there are k(k+1)/2.
- Across steps there is: the curvature gradient along a rotated direction is a known mix of them. For two eigenvectors, probes along $(u_1 \pm u_2)/\sqrt2$ give $\nabla C_{11} + \nabla C_{22}$ (sum) and $\nabla C_{12}$ (half the difference).
- Alternate the probe sets, keep the vectors not refreshed this step, and run the full `sdcp` on their Gram matrix. No gain, no recursion. 2k+1 gradients, k(k+1)/2 stored vectors.
- Staleness: about k/2 steps (1 step for k = 2 or 3 with non-orthogonal probe sets). Fine for small k (a 1-step lag was harmless), worse as k grows; needs the tracked basis not to rotate inside the critical block between steps.

### 3. Left over from the controller proposal (another AI, toy model only)

Not yet discussed or tested; each is separable.

- **A gain without pair gradients.** One scalar for every entry, from the diagonal probes: $b = \tfrac{\rho}{2}\,|\sum_m x_m \nabla C_{mm}|^2 / |x|^2$, smoothed over steps. A candidate $\tilde b$ for idea 2.
- **PI instead of deadbeat.** Separate proportional and integral gains (0.25 and 0.015 in units of $1/b$) instead of the recursion above. Slower, but tolerates a much worse gain.
- **No SDCP at all.** $X$ = PSD projection of (integrator + gain × ($C$ − edge)). Replaces the exact diagonal solve too; everything here suggests keeping the exact solve where it is available.
- **Spare directions.** Track 1–2 more vectors than are critical, so the Ritz values of a near-degenerate pair are not underestimated.

Already adopted from it: the exact step.

### 4. Cutting planes

Same threshold; add the top eigenvector of the predicted block as a new direction until feasible. ~k+2 gradients per round. Still guesses the directions; only pays from k ≈ 6.

### Not useful

Pairs only among critical eigenvectors: all tracked ones are critical here.

## Next

1. Staggered thresholds at 1 substep with the exact step, then k = 3 and a smaller gap.
2. Idea 2 for two eigenvalues: one scalar update on $X_{12}$, gain from one pair gradient every step first (tests the update alone), then the cheaper gains.
3. Idea 2b for two eigenvalues as the comparison: alternate the two probe sets, full `sdcp`.
