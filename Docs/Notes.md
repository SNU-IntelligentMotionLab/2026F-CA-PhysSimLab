# Physics-Based Simulation Lab

Explicit / Implicit Euler · RK4 · PBD · XPBD, with demos in **PhysSim** and **SoftBodySim**.

## Outline

1. [Time Integration: 1D Spring](#1-time-integration-1d-spring)
   - [Test problem](#test-problem) · [Explicit Euler](#explicit-euler) · [RK4](#rk4) · [Implicit Euler](#implicit-euler) · [Comparison](#comparison)
   - [Demo: hanging spring](#demo-hanging-spring)
2. [Particle System: General Form](#2-particle-system-general-form)
   - [Mass-spring model](#mass-spring-model) · [General form](#general-form) · [Constraints as energy](#constraints-as-energy)
   - [Implicit Euler as optimization](#implicit-euler-as-optimization) · [Exact implicit is hard](#exact-implicit-is-hard)
3. [Position Based Dynamics (PBD)](#3-position-based-dynamics-pbd)
   - [PBD idea](#pbd-idea) · [PBD on a mass-spring](#pbd-on-a-mass-spring) · [One substep on a 2D beam](#pbd-one-substep-on-a-2d-beam)
   - [General form](#pbd-general-form) · [Common constraints](#common-constraints)
   - [Implementation](#implementation-pbd-solver) · [Demo: PBD on a 2D beam](#demo-pbd-on-a-2d-beam)
4. [Extended PBD (XPBD)](#4-extended-pbd-xpbd)
   - [XPBD idea](#xpbd-idea) · [XPBD on a mass-spring](#xpbd-on-a-mass-spring) · [One substep on a 2D beam](#xpbd-one-substep-on-a-2d-beam)
   - [XPBD vs PBD](#xpbd-vs-pbd) · [General form](#xpbd-general-form)
   - [Implementation](#implementation-xpbd-solver) · [Demo: XPBD on a 2D beam](#demo-xpbd-on-a-2d-beam)
5. [Application: XPBD with Various Constraints](#5-application-xpbd-with-various-constraints)
6. [Advanced Topics](#6-advanced-topics)
   - [Advanced energy models](#advanced-energy-models) · [Advanced solvers](#advanced-solvers)
7. [Summary](#7-summary)
8. [References](#references)

---

## 1. Time Integration: 1D Spring

### Test problem

- Mass $m$ attached to a wall by one spring: $m\ddot x = -kx$
- State $\mathbf z = (x, v)$, slope $\dot{\mathbf z} = (v,\ -\tfrac{k}{m}x)$
- **Explicit**: slope at the known state
- **Implicit**: slope at the unknown next state

### Explicit Euler

$$\mathbf z_{n+1} = \mathbf z_n + h\,\dot{\mathbf z}_n,\qquad x_{n+1} = x_n + h v_n,\quad v_{n+1} = v_n - h\tfrac{k}{m}x_n$$

- Energy $\times(1 + h^2k/m)$ every step ⇒ diverges for any $h$
- Stiff (large $k/m$) ⇒ tiny $h$ required

| One step | Step by step |
|:---:|:---:|
| <img src="img/step_explicit.png" width="240"> | <img src="img/steps_explicit.gif" width="440"> |

### RK4

$$k_1 = \dot{\mathbf z}|_{\mathbf z_n},\quad k_2 = \dot{\mathbf z}|_{\mathbf z_n + \frac h2 k_1},\quad k_3 = \dot{\mathbf z}|_{\mathbf z_n + \frac h2 k_2},\quad k_4 = \dot{\mathbf z}|_{\mathbf z_n + h k_3}$$

$$\mathbf z_{n+1} = \mathbf z_n + \tfrac h6(k_1 + 2k_2 + 2k_3 + k_4)$$

- Matches Taylor up to $h^4$ ⇒ global error $O(h^4)$
- Still conditionally stable

| One step | Step by step |
|:---:|:---:|
| <img src="img/step_rk4.png" width="340"> | <img src="img/steps_rk4.gif" width="440"> |

### Implicit Euler

$$\mathbf z_{n+1} = \mathbf z_n + h\,\dot{\mathbf z}_{n+1},\qquad v_{n+1} = v_n - h\tfrac{k}{m}x_{n+1},\quad x_{n+1} = x_n + h v_{n+1}$$

- Linear spring ⇒ closed form: $x_{n+1} = \dfrac{x_n + h v_n}{1 + h^2k/m}$
- Energy $\times 1/(1 + h^2k/m)$ ⇒ unconditionally stable
- Price: numerical damping (stronger for fast oscillations)

| One step | Step by step |
|:---:|:---:|
| <img src="img/step_implicit.png" width="240"> | <img src="img/steps_implicit.gif" width="440"> |

### Comparison

Same $h$: explicit spirals out, implicit spirals in, RK4 stays on the orbit.

<img src="img/phase_all.gif" width="560">

### Demo: hanging spring

PhysSim `spring` scene: fixed node + 1 kg bob, rest length 1 m, starts stretched 0.3 m, no gravity. Each frame runs `substeps` steps of size $h$.

```
# slope ż = (v, a),  x_0: fixed node
ż(x, v):
    d = x - x_0;  l = |d|;  n = d / l
    C = l - L
    return (v, -(k/m)·C·n)

# Explicit Euler
(dx, dv) = ż(x, v)
x += h·dx;  v += h·dv

# RK4
k_1 = ż(z);              k_2 = ż(z + h/2·k_1)
k_3 = ż(z + h/2·k_2);    k_4 = ż(z + h·k_3)
z += h/6·(k_1 + 2·k_2 + 2·k_3 + k_4)

# Implicit Euler
x̃ = x + h·v
d = x̃ - x_0;  l = |d|;  n = d / l
C = l - L;  α̃ = 1/(k·h²)
x_new = x̃ - C·w/(w + α̃)·n
v = (x_new - x)/h;  x = x_new
```

$k = 400$, 1 substep ($h = 1/30$ s), $t = 1.5$ s:

| Explicit Euler | RK4 | Implicit Euler (XPBD) |
|:---:|:---:|:---:|
| <img src="img/spring_explicit.png" width="260"> | <img src="img/spring_rk4.png" width="260"> | <img src="img/spring_implicit.png" width="260"> |
| amplitude grows, bob leaves the screen | still oscillating | damped out |

---

## 2. Particle System: General Form

### Mass-spring model

- Spring $(i,j)$, rest length $L$, stiffness $k$
- $l = \lVert\mathbf x_j - \mathbf x_i\rVert,\quad \mathbf n = (\mathbf x_j - \mathbf x_i)/l$
- $U_s = \tfrac12 k(l - L)^2,\quad \mathbf f_i = k(l - L)\mathbf n = -\mathbf f_j$
- $m_i\ddot{\mathbf x}_i = m_i\mathbf g + \sum \mathbf f_i$

### General form

Stack all particles $\mathbf x \in \mathbb R^{3N}$, with $U(\mathbf x)$ the total spring energy: $\mathbf M\ddot{\mathbf x} = \mathbf M\mathbf g - \nabla U(\mathbf x)$.

- **Explicit**: $\mathbf v_{n+1} = \mathbf v_n + h(\mathbf g - \mathbf M^{-1}\nabla U(\mathbf x_n)),\quad \mathbf x_{n+1} = \mathbf x_n + h\mathbf v_n$
- **Implicit**: $\mathbf v_{n+1} = \mathbf v_n + h(\mathbf g - \mathbf M^{-1}\nabla U(\mathbf x_{n+1})),\quad \mathbf x_{n+1} = \mathbf x_n + h\mathbf v_{n+1}$

Eliminating $\mathbf v_{n+1}$ from the implicit form:

$$\mathbf M\,\frac{\mathbf x_{n+1} - \tilde{\mathbf x}}{h^2} = -\nabla U(\mathbf x_{n+1}),\qquad \tilde{\mathbf x} = \mathbf x_n + h\mathbf v_n + h^2\mathbf g$$

$\tilde{\mathbf x}$ is the predicted position (inertia + gravity only).

### Constraints as energy

- Spring = condition "length should be $L$": $C = l - L$, so $U_s = \tfrac12 kC^2$, $\mathbf f = -kC\nabla C$
- Area, volume, bending angle, … → constraint $C_j(\mathbf x) = 0$

$$U(\mathbf x) = \sum_j \tfrac12 k_j C_j(\mathbf x)^2,\qquad \mathbf f = -\sum_j k_j C_j \nabla C_j$$

### Implicit Euler as optimization

The implicit update is the optimality condition $\nabla E = 0$ of the incremental potential:

$$\mathbf x_{n+1} = \arg\min_{\mathbf x} E(\mathbf x),\qquad E(\mathbf x) = \frac{1}{2h^2}\lVert\mathbf x - \tilde{\mathbf x}\rVert_{\mathbf M}^2 + U(\mathbf x)$$

Newton step, with $\mathbf K = \nabla^2 U$:

$$(\mathbf M + h^2\mathbf K(\mathbf x_k))\,\Delta\mathbf x = -\mathbf M(\mathbf x_k - \tilde{\mathbf x}) - h^2\nabla U(\mathbf x_k)$$

- Quadratic $E$ ⇒ one iteration
- Approximate $E$ as quadratic and take one step ⇒ Baraff & Witkin (1998)

### Exact implicit is hard

- 3×3 grid of particles ⇒ 18×18 system $\mathbf M + h^2\mathbf K$
- $\mathbf K$ depends on $\mathbf x$ ⇒ rebuild and solve every step
- Real meshes ⇒ large sparse solve

<img src="img/implicit_matrix.png" width="420">

---

## 3. Position Based Dynamics (PBD)

### PBD idea

**Predict → Project (repeat $n_\text{iter}$ times) → Update**

| Predict | Project | Update |
|---|---|---|
| $\mathbf p = \tilde{\mathbf x} = \mathbf x_n + h\mathbf v_n + h^2\mathbf g$ | move $\mathbf p$ along $\nabla C_j$ by a **fraction** $s$ of the way to $C_j = 0$ | $\mathbf x_{n+1} = \mathbf p,\ \mathbf v_{n+1} = (\mathbf p - \mathbf x_n)/h$ |

- Project = sweep all constraints, **repeat $n_\text{iter}$ times** (Gauss–Seidel)
- Per sweep $s' = 1 - (1-s)^{1/n_\text{iter}}$ ⇒ all sweeps together remove a **fraction** $s$ of the error
- Müller et al. 2007: **no force integration**, rarely diverges even for large $h$

### PBD on a mass-spring

Masses $m_i$, $w_i = 1/m_i$; $C = l - L$, $\nabla_{\mathbf p_j}C = -\nabla_{\mathbf p_i}C = \mathbf n$.

1. **State**: $\mathbf x$, every spring at $l = L$
2. **Predict**: $\mathbf p = \mathbf x + h\mathbf v + h^2\mathbf g$ (springs stretch, $l > L$)
3. **Project**, each spring: $\lambda = -s'C/(w_i + w_j)$, $\Delta\mathbf p_{i,j} = \mp w_{i,j}\lambda\,\mathbf n$, repeated $n_\text{iter}$ times ($\Delta l = -s'C$, split $w_i : w_j$)
4. **Update**: $\mathbf v \leftarrow (\mathbf p - \mathbf x)/h,\ \mathbf x \leftarrow \mathbf p$

- Ends move $\propto w_i$: **the lighter end moves more**
- $s = 1$ ⇒ exact length $L$
- $s' = 1-(1-s)^{1/n}$ ⇒ $1-(1-s')^n = s$: **iteration count cancels**
- $s$ has no $k$, no $h$ ⇒ **not physical**, still depends on $h$
- **Rarely diverges**

### PBD: one substep on a 2D beam

Each frame is one spring projection (Gauss–Seidel, red: current spring).

<img src="img/pbd.gif" width="320">

### PBD general form

Only the constraints $\mathbf C(\mathbf p) = \mathbf 0$ (no inertia, no stiffness); each step moves along the mass-weighted gradient:

$$\Delta\mathbf p = \mathbf M^{-1}\nabla\mathbf C^\top\boldsymbol\lambda$$

**First-order Taylor** $\mathbf C(\mathbf p + \Delta\mathbf p) \approx \mathbf C(\mathbf p) + \nabla\mathbf C\,\Delta\mathbf p = \mathbf 0$ ⇒ linear system:

$$\nabla\mathbf C\,\mathbf M^{-1}\nabla\mathbf C^\top\boldsymbol\lambda = -\mathbf C(\mathbf p)$$

Solved **one constraint at a time**, scaled by $s'$ (Gauss–Seidel):

$$\lambda_j = \frac{-s'\,C_j(\mathbf p)}{\sum_i w_i\lVert\nabla_{\mathbf p_i}C_j\rVert^2},\qquad \Delta\mathbf p_i = w_i\nabla_{\mathbf p_i}C_j\,\lambda_j$$

Spring: $\nabla_{\mathbf p_j}C = -\nabla_{\mathbf p_i}C = \mathbf n$ ⇒ $\lambda = -s'C/(w_i + w_j)$, the mass-spring update.

### Common constraints

With $\mathbf e_1 = \mathbf p_2 - \mathbf p_1,\ \mathbf e_2 = \mathbf p_3 - \mathbf p_1,\ \mathbf e_3 = \mathbf p_4 - \mathbf p_1$:

| Constraint | $C$ | Gradient |
|---|---|---|
| Distance | $\lVert\mathbf p_2 - \mathbf p_1\rVert - L$ | $\nabla C = \pm\mathbf n$ |
| Triangle area | $\tfrac12\lVert\mathbf e_1\times\mathbf e_2\rVert - A_0$ | $\nabla_{\mathbf p_2}C = \tfrac12\mathbf e_2\times\mathbf n,\ \nabla_{\mathbf p_3}C = \tfrac12\mathbf n\times\mathbf e_1$ |
| Tet volume | $\tfrac16(\mathbf e_1\times\mathbf e_2)\cdot\mathbf e_3 - V_0$ | $\nabla_{\mathbf p_2}C = \tfrac16\mathbf e_2\times\mathbf e_3,\ \nabla_{\mathbf p_3}C = \tfrac16\mathbf e_3\times\mathbf e_1,\ \nabla_{\mathbf p_4}C = \tfrac16\mathbf e_1\times\mathbf e_2$ |
| Bending | $\arccos(\mathbf n_1\cdot\mathbf n_2) - \varphi_0$ | $\mathbf n_1, \mathbf n_2$: normals of two adjacent triangles |

### Implementation: PBD solver

PhysSim `beam2d` / `beam3d`: cantilever beam (grid + diagonal springs), one end fixed. $s \in [0, 1]$ with the iteration correction $s'$, so $n_\text{iter}$ no longer changes the stiffness, but the stiffness **still changes with $h$**.

```
# iteration correction (Müller 2007)
s' = 1 - (1 - s)^(1/n_iter)
x̃ = x + h·v + h²·g

# projection loop (Gauss–Seidel)
repeat n_iter times:
    for each spring (i, j):
        d = x̃_j - x̃_i;  l = |d|;  n = d / l
        C = l - L
        λ = -s'·C / (w_i + w_j)
        x̃_i -= w_i·λ·n;  x̃_j += w_j·λ·n

v = (x̃ - x)/h;  x = x̃
```

### Demo: PBD on a 2D beam

$s = 0.95$, $t = 6$ s.

- 10 substeps: 5 vs 50 iterations ⇒ **same sag** (correction cancels $n_\text{iter}$)
- 40 substeps ⇒ much stiffer ⇒ **stiffness still depends on $h$**

| 10 substeps, 5 iterations | 10 substeps, 50 iterations | 40 substeps, 5 iterations |
|:---:|:---:|:---:|
| <img src="img/beam2d_pbd_sub10_it5.png" width="260"> | <img src="img/beam2d_pbd_sub10_it50.png" width="260"> | <img src="img/beam2d_pbd_sub40_it5.png" width="260"> |

---

## 4. Extended PBD (XPBD)

### XPBD idea

**Predict → Project (repeat until converged) → Update**

| Predict | Project | Update |
|---|---|---|
| $\mathbf p = \tilde{\mathbf x} = \mathbf x_n + h\mathbf v_n + h^2\mathbf g,\ \boldsymbol\lambda = 0$ | each constraint $j$ alone: **implicit Euler** for $C_j$; update $\lambda_j$, move $\mathbf p$ along $\nabla C_j$ | $\mathbf x_{n+1} = \mathbf p,\ \mathbf v_{n+1} = (\mathbf p - \mathbf x_n)/h$ |

- Macklin et al. 2016: each step = **implicit Euler**, approximated **one constraint at a time**
- Iterate ⇒ converges **close to implicit Euler** $\mathbf x_{n+1}$; stiffness from $k$ via $\tilde\alpha = 1/(kh^2)$
- Stopped early ⇒ not converged ⇒ **softer** than $k$

### XPBD on a mass-spring

**Setup.** Masses $m_i$, $w_i = 1/m_i$, stiffness $k$, $\tilde\alpha = 1/(kh^2)$. Implicit Euler couples all springs:

$$m_i(\mathbf x_i - \tilde{\mathbf x}_i) = -h^2k\sum_s C_s\nabla_{\mathbf x_i}C_s$$

With the **per-spring** multiplier $\lambda_s = -C_s/\tilde\alpha$ ($= h^2\times$ spring force):

$$\mathbf g_i \equiv m_i(\mathbf x_i - \tilde{\mathbf x}_i) - \sum_s\lambda_s\nabla_{\mathbf x_i}C_s = 0,\qquad c_s \equiv C_s(\mathbf x) + \tilde\alpha\lambda_s = 0$$

$\tilde\alpha \to 0$ ⇒ $C_s = 0$ (hard); no term is multiplied by $k$ ⇒ **stable for large $k$**.

**Solve one spring.**

- Approximation $\mathbf g \approx 0$: **solve per spring** instead of one big system
  - $\mathbf g = 0$ at start ($\mathbf p = \tilde{\mathbf x}$, $\lambda = 0$); $\mathbf n$ rotates only slightly ⇒ $\mathbf g$ stays small
- Linearize $c_s$ for spring $s = (i,j)$ with $\Delta\mathbf p_i = -w_i\mathbf n\Delta\lambda_s$, $\Delta\mathbf p_j = w_j\mathbf n\Delta\lambda_s$:

$$\Delta\lambda_s = \frac{-C_s(\mathbf p) - \tilde\alpha\lambda_s}{w_i + w_j + \tilde\alpha},\qquad \lambda_s \leftarrow \lambda_s + \Delta\lambda_s$$

- Springs one at a time, each using the updated $\mathbf p$ ⇒ **Gauss–Seidel-like**
- Check: 1D ($\mathbf n$ fixed) ⇒ $\mathbf g = 0$ exactly, **matches implicit Euler**

### XPBD: one substep on a 2D beam

Left: implicit Euler (Newton), one global linear solve per iteration. Right: XPBD, one spring at a time (red: current spring).

<img src="img/implicit_vs_xpbd.gif" width="620">

### XPBD vs PBD

| | PBD | XPBD |
|---|---|---|
| Update | $\lambda = \dfrac{-s'C}{w_i + w_j}$ | $\Delta\lambda = \dfrac{-C - \tilde\alpha\lambda}{w_i + w_j + \tilde\alpha}$ |
| Parameter | $s$: **no** $k$, **no** $h$ | $\tilde\alpha = 1/(kh^2)$: $k$ and $h$ **enter directly** |
| Converges to | all sweeps remove a fraction $s$ of $C$ (with $s'$) | $C + \tilde\alpha\lambda = 0$ (force ↔ inertia) |
| Stiffness | **depends on** $h$ | set by $k$; $\tilde\alpha \to 0$ ⇒ PBD with $s = 1$ |

### XPBD general form

$$\mathbf g \equiv \mathbf M(\mathbf x - \tilde{\mathbf x}) - \nabla\mathbf C^\top\boldsymbol\lambda = 0,\qquad \mathbf c \equiv \mathbf C(\mathbf x) + \tilde{\boldsymbol\alpha}\boldsymbol\lambda = 0,\qquad \tilde\alpha_j = 1/(k_jh^2)$$

**First-order Taylor** (no geometric stiffness) ⇒ linear system:

$$\begin{pmatrix}\mathbf M & -\nabla\mathbf C^\top\\ \nabla\mathbf C & \tilde{\boldsymbol\alpha}\end{pmatrix}\begin{pmatrix}\Delta\mathbf x\\ \Delta\boldsymbol\lambda\end{pmatrix} = -\begin{pmatrix}\mathbf g\\ \mathbf C + \tilde{\boldsymbol\alpha}\boldsymbol\lambda\end{pmatrix}$$

$\mathbf g \approx 0$ ⇒ $(\nabla\mathbf C\mathbf M^{-1}\nabla\mathbf C^\top + \tilde{\boldsymbol\alpha})\Delta\boldsymbol\lambda = -\mathbf C - \tilde{\boldsymbol\alpha}\boldsymbol\lambda$, solved **one constraint at a time**:

$$\Delta\lambda_j = \frac{-C_j(\mathbf p) - \tilde\alpha_j\lambda_j}{\sum_i w_i\lVert\nabla_{\mathbf p_i}C_j\rVert^2 + \tilde\alpha_j},\qquad \Delta\mathbf p_i = w_i\nabla_{\mathbf p_i}C_j\Delta\lambda_j$$

### Implementation: XPBD solver

The only changes from PBD are $\tilde\alpha = 1/(kh^2)$ from the physical $k$ and the **accumulated** $\lambda$.

```
α̃ = 1/(k·h²)
x̃ = x + h·v + h²·g;  λ = 0

# iterate: c → 0, approaches implicit Euler
repeat n_iter times:
    for each spring s = (i, j):
        d = x̃_j - x̃_i;  l = |d|;  n = d / l
        C = l - L
        Δλ = (-C - α̃·λ_s) / (w_i + w_j + α̃)
        λ_s += Δλ
        x̃_i -= w_i·Δλ·n;  x̃_j += w_j·Δλ·n

v = (x̃ - x)/h;  x = x̃
```

### Demo: XPBD on a 2D beam

$k = 2\times10^4$ N/m, $t = 4$ s.

- 50 iterations: 10 vs 40 substeps ⇒ **same sag** (set by $k$)
- 10 substeps × 5 iterations: not converged ⇒ **softer**

| 10 substeps, 5 iterations | 10 substeps, 50 iterations | 40 substeps, 50 iterations |
|:---:|:---:|:---:|
| <img src="img/beam2d_xpbd_sub10_it5.png" width="260"> | <img src="img/beam2d_xpbd_sub10_it50.png" width="260"> | <img src="img/beam2d_xpbd_sub40_it50.png" width="260"> |

---

## 5. Application: XPBD with Various Constraints

SoftBodySim: volumetric soft body (tet mesh) with XPBD.

- **Soft constraints**
  - Edge: $C = l/L - 1$
  - Tet volume: $C = V/V_0 - 1,\quad V = \tfrac16\mathbf e_1\cdot(\mathbf e_2\times\mathbf e_3)$
- **Hard constraints**
  - Floor / walls: $C = \mathbf n\cdot\mathbf x - d \ge 0$, $\alpha = 0$
  - Coulomb friction

| Edge only | Edge + volume |
|:---:|:---:|
| <img src="img/toysim_cat_vol0.png" width="340"> | <img src="img/toysim_cat_vol1.png" width="340"> |

---

## 6. Advanced Topics

### Advanced energy models

- Continuum (FEM): deformation gradient $\mathbf F = \partial\mathbf x/\partial\mathbf X$
- Energy density $\Psi(\mathbf F)$ per element: $U = \sum_e V_e\,\Psi(\mathbf F_e)$
- **StVK** (St. Venant–Kirchhoff)
  - $\mathbf E = \tfrac12(\mathbf F^\top\mathbf F - \mathbf I),\quad \Psi = \mu\lVert\mathbf E\rVert_F^2 + \tfrac{\lambda}{2}(\operatorname{tr}\mathbf E)^2$
  - Sifakis & Barbič. FEM simulation of 3D deformable solids. SIGGRAPH Course 2012
- **Neo-Hookean**
  - $J = \det\mathbf F,\quad \Psi = \tfrac{\mu}{2}(\operatorname{tr}(\mathbf F^\top\mathbf F) - 3) - \mu\ln J + \tfrac{\lambda}{2}(\ln J)^2$
  - Smith, de Goes, Kim. Stable Neo-Hookean flesh simulation. ACM TOG 2018
  - Macklin, Müller. A constraint-based formulation of stable Neo-Hookean materials. MIG 2021

### Advanced solvers

- **Projective Dynamics**: Bouaziz et al. SIGGRAPH 2014
- **Vertex Block Descent (VBD)**: Chen et al. SIGGRAPH 2024

---

## 7. Summary

| Method | Update | Stability | Stiffness |
|---|---|---|---|
| Explicit Euler | $z_{n+1} = z_n + h\,\dot z_n$ | severe limit on $h$ | physical ($k$) |
| RK4 | $z_{n+1} = z_n + \frac h6(k_1 + 2k_2 + 2k_3 + k_4)$ | limit on $h$ | physical ($k$) |
| Implicit Euler | $z_{n+1} = z_n + h\,\dot z_{n+1}$ | unconditional | physical ($k$), global solve |
| PBD | $\lambda = \frac{-s'C}{w_i + w_j}$ | rarely diverges | non-physical ($s$), depends on $h$ |
| XPBD | $\Delta\lambda = \frac{-C - \tilde\alpha\lambda}{w_i + w_j + \tilde\alpha}$ | rarely diverges | physical ($\tilde\alpha = 1/(kh^2)$), local solves |

## References

- D. Baraff, A. Witkin. Large steps in cloth simulation. SIGGRAPH 1998.
- M. Müller, B. Heidelberger, M. Hennix, J. Ratcliff. Position based dynamics. JVCIR 18(2), 2007.
- J. Bender, M. Müller, M. A. Otaduy, M. Teschner, M. Macklin. A survey on position-based simulation methods in computer graphics. CGF 33(6), 2014.
- M. Macklin, M. Müller, N. Chentanez. XPBD: Position-based simulation of compliant constrained dynamics. MIG 2016.
- E. Sifakis, J. Barbič. FEM simulation of 3D deformable solids: a practitioner's guide to theory, discretization and model reduction. SIGGRAPH Course 2012.
- B. Smith, F. de Goes, T. Kim. Stable Neo-Hookean flesh simulation. ACM TOG 37(2), 2018.
- M. Macklin, M. Müller. A constraint-based formulation of stable Neo-Hookean materials. MIG 2021.
- S. Bouaziz, S. Martin, T. Liu, L. Kavan, M. Pauly. Projective dynamics: fusing constraint projections for fast simulation. ACM TOG 33(4), 2014.
- A. H. Chen, Z. Liu, Y. Yang, C. Yuksel. Vertex block descent. ACM TOG 43(4), 2024.
