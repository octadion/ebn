# Formal Mathematical Analysis & Proofs for Executive-Bidding Networks (Phase 2)

**Date:** 2026-12-30  
**Scope:** Exact specification, formal proofs, boundary conditions, and honest assumption audits for Propositions 1–4 of **Executive-Bidding Networks (EBN)**. Every gradient barrier and invariant below is programmatically verified by [`tests/test_math_and_grads.py`](../tests/test_math_and_grads.py).

---

## 0. Notation & Dynamical Specification

Let an input $x \in \mathbb{R}^{d_{\text{in}}}$ be encoded into an initial shared latent workspace state $z_0 = \text{Enc}_\theta(x) \in \mathbb{R}^d$, with $z_{-1} \equiv z_0$, initial executive hidden state $s_{-1} = \mathbf{0} \in \mathbb{R}^{d_s}$, and initial configurator vector $g_{-1} = \mathbf{0} \in \mathbb{R}^{d_g}$. EBN consists of:

- Shared encoder $\text{Enc}_\theta$, shared workspace normalization $\text{LN}_\omega$, and shared readout $\text{Readout}_\phi$.
- A fixed pool of $K$ **Local Specialists** $\{ \mathcal{S}_1, \dots, \mathcal{S}_K \}$. Specialist $k$ has disjoint parameter sets:
  - Competence sensor (low-rank bottleneck autoencoder, rank $r \ll d$): $\theta_k^{\text{ae}} = (e_k, d_k)$.
  - Action proposal network (with zero-initialized FiLM modulation): $\theta_k^{\text{act}} = (f_k, \gamma_k, \beta_k)$, containing **no** cross-sample statistics (no BatchNorm).
- A stateful **Unifying Executive** $U_\psi$ parameterized by $\psi$ (GRU cell + arbitration, modulation, halting, and step-size heads).

For each internal step $t = 0, 1, \dots, T_{\max} - 1$:

1. **Intrinsic Manifold Competence Energy (with stop-gradient on $z_t$):**
   $$E_{t,k} = E_k(\text{sg}(z_t)) = \frac{1}{d} \left\| \text{sg}(z_t) - d_k\!\left(e_k(\text{sg}(z_t))\right) \right\|_2^2 \ge 0.$$
2. **Honest Bottom-Up Bids:**
   $$b_{t,k} = \text{softmax}_k\!\left(-\frac{\text{sg}(E_{t,k})}{\tau_b}\right), \qquad \tau_b > 0.$$
3. **FiLM-Modulated Action Proposals:**
   $$\Delta z_{t,k} = f_k(z_t; g_{t-1}) = W_{k,2}\Big((1 + \gamma_k(g_{t-1})) \odot \phi(W_{k,1} z_t + b_{k,1}) + \beta_k(g_{t-1})\Big) + b_{k,2}.$$
4. **Metacognitive Monitoring Signals (all stop-gradiented):**
   $$u_t = \min_{k \in \{1,\dots,K\}} \text{sg}(E_{t,k}), \qquad b^c_{t,k} = \text{softmax}_k\!\left(-\frac{\text{sg}(E_{t,k})}{\max(u_t,\, \tau_b)}\right), \qquad \widehat{\Delta z}_{t,k} = \frac{\text{sg}(\Delta z_{t,k})}{\|\text{sg}(\Delta z_{t,k})\|_2 + \epsilon},$$
   $$C_t = 1 - \left\|\sum_{k=1}^K b^c_{t,k}\,\widehat{\Delta z}_{t,k}\right\|_2^2 = \frac{1}{2}\sum_{j,k} b^c_{t,j} b^c_{t,k}\left\|\widehat{\Delta z}_{t,j} - \widehat{\Delta z}_{t,k}\right\|_2^2 \in [0, 1], \qquad \delta_t = \frac{1}{d}\left\|\text{sg}(z_t) - \text{sg}(z_{t-1})\right\|_2^2.$$
   *(Epistemic conflict $C_t$ is the bounded spherical dispersion of specialist action directions weighted by relative competence $E_{t,k} / \max(u_t, \tau_b)$: it introduces zero extra hyperparameters, is invariant to action-norm shrinkage under OOD noise, vanishes when a single specialist dominates or proposals align, and approaches $1$ under multi-law ambiguity or off-manifold disagreement.)*
5. **Top-Down Executive Update & Exact-Zero Sparsemax Arbitration:**
   $$s_t = \text{GRU}_\psi\!\left([z_t \| b_t \| u_t \| C_t \| \delta_t], s_{t-1}\right), \qquad v_t = -\frac{\text{sg}(E_t)}{\tau_b} + \alpha W_{\text{arb}} s_t,$$
   $$w_t = \text{Sparsemax}(v_t) \in \Delta^{K-1}, \qquad g_t = \tanh(W_{\text{mod}} s_t), \qquad \lambda_t = \sigma(w_{\text{halt}}^\top s_t + b_{\text{halt}}), \qquad \eta_t = \sigma(w_\eta^\top s_t + b_\eta).$$
6. **Workspace Transition & Readout:**
   $$z_{t+1} = \text{LayerNorm}\!\left(z_t + \eta_t \sum_{k=1}^K w_{t,k} \Delta z_{t,k}\right), \qquad \hat{y}_{t+1} = \text{Readout}_\phi(z_{t+1}).$$
7. **Truncated PonderNet Halting Distribution:**
   With survival $S_0 = 1$, for $m = 1, \dots, T_{\max}-1$: $p_m = S_{m-1}\lambda_{m-1}$ and $S_m = S_{m-1}(1 - \lambda_{m-1})$; finally $p_{T_{\max}} = S_{T_{\max}-1}$ so $\sum_{m=1}^{T_{\max}} p_m = 1$ identically. The tail-lumped geometric prior $q(m; \lambda_p)$ sets $q_m = (1 - \lambda_p)^{m-1}\lambda_p$ for $m < T_{\max}$ and $q_{T_{\max}} = (1 - \lambda_p)^{T_{\max}-1}$, satisfying $\sum_{m=1}^{T_{\max}} q_m = 1$ and $\text{KL}(p \| q) = 0 \iff \lambda_m = \lambda_p\ \forall m < T_{\max}$.
8. **Composite Training Objective:**
   $$\mathcal{L} = \underbrace{\frac{1}{B}\sum_{n=1}^B \sum_{m=1}^{T_{\max}} p_{n,m}\,\ell(\hat{y}_{n,m}, y_n)}_{\mathcal{L}_{\text{task}}} + \beta_p \underbrace{\frac{1}{B}\sum_{n=1}^B \text{KL}(p_n \| q)}_{\mathcal{L}_{\text{ponder}}} + \beta_e \underbrace{\frac{1}{B T_{\max}}\sum_{n,t,k} \text{sg}(w_{n,t,k}) E_{n,t,k}}_{\mathcal{L}_{\text{energy}}} + \beta_b \underbrace{K \sum_{k=1}^K \bar{f}_k \bar{P}_k}_{\mathcal{L}_{\text{balance}}},$$
   where $\bar{f}_k = \frac{1}{B T_{\max}}\sum_{n,t}\text{sg}(w_{n,t,k})$ and $\bar{P}_k = \frac{1}{B T_{\max}}\sum_{n,t}\text{softmax}_k(v_{n,t})$.

*(Remark on spatial/sequential extension `GridEBN`: Replacing vector linear layers with $1\times 1$ / $3\times 3$ convolutions and pooling $z_t$ spatially for $U_\psi$ preserves every stop-gradient barrier and all four propositions below identically.)*

---

## Proposition 1: Exact Zero-Gradient Isolation & Bounded Catastrophic Forgetting

### Statement
Let $\mathcal{B} = \{(x_n, y_n)\}_{n=1}^B$ be a training mini-batch and let $k \in \{1, \dots, K\}$ be a specialist index.

1. **(Exact Zero-Gradient Isolation)** Suppose $w_{n,t,k} = 0$ for all $n \in \{1, \dots, B\}$ and all $t \in \{0, \dots, T_{\max}-1\}$. Assuming finite forward activations, the exact gradient of the full composite loss $\mathcal{L}$ satisfies:
   $$\nabla_{\theta_k^{\text{act}}} \mathcal{L} = \mathbf{0} \qquad \text{and} \qquad \nabla_{\theta_k^{\text{ae}}} \mathcal{L} = \mathbf{0}.$$
2. **(Sufficient Sub-Manifold Separation Margin)** Suppose the executive arbitration bias is bounded, $\|W_{\text{arb}} s_t\|_\infty \le M_{\text{arb}}$. On a new task manifold $\mathcal{M}_{\text{new}}$, suppose there exists an active specialist $j \neq k$ achieving $E_j(z) \le \epsilon_{\text{in}}$, while specialist $k$ (trained on a disjoint prior manifold $\mathcal{M}_{\text{old}}$) exhibits cross-manifold reconstruction error $E_k(z) \ge \Delta_{\text{cross}}$. If
   $$\frac{\Delta_{\text{cross}} - \epsilon_{\text{in}}}{\tau_b} \ge 1 + 2\alpha M_{\text{arb}},$$
   then Sparsemax guarantees $w_{t,k}(z) = 0$ identically for all $z \in \mathcal{M}_{\text{new}}$.
3. **(Zero / Bounded Continual Forgetting)** Let Task 1 occupy latent manifold $\mathcal{M}_1$ handled solely by specialist subset $A_1 \subset \{1,\dots,K\}$, and let Task 2 occupy $\mathcal{M}_2$ satisfying the margin condition in Part (2) for all $k \in A_1$. Under SGD (or AdamW with zero weight decay / masked momentum on zero-gradient parameters):
   - **(Frozen shared front-end/head, e.g., cached frozen backbone features in Suite 2B & fixed readout):** If shared parameters $(\theta, \psi, \phi)$ are held fixed on Task 2 (or do not move on $\mathcal{M}_1$), then Task 1 parameters $\theta_k^{\text{act}}, \theta_k^{\text{ae}}$ ($k \in A_1$) remain bit-for-bit unchanged and Task 1 catastrophic forgetting is **identically zero**.
   - **(Jointly fine-tuned shared layers):** If shared parameters $(\theta, \psi, \phi)$ drift by $\|\Delta \Theta_{\text{shared}}\|_2 \le \rho$ during Task 2 while specialist parameters for $k \in A_1$ remain strictly frozen by Part (1), and the unrolled Task 1 risk $R_1(\Theta)$ is $L_{\text{shared}}$-Lipschitz in $\Theta_{\text{shared}}$, then backward forgetting is bounded by
     $$R_1(\Theta^{(2)}) - R_1(\Theta^{(1)}) \le L_{\text{shared}} \rho,$$
     completely eliminating parameter interference from the specialist capacity pool.

### Proof

**Part 1 (Exact Zero-Gradient Isolation):**
We trace the computational graph from each of the four loss terms to $\theta_k^{\text{act}}$ and $\theta_k^{\text{ae}}$:

- **Path to $\theta_k^{\text{ae}}$:** The autoencoder parameters $(e_k, d_k)$ appear *only* in $E_{n,t,k} = E_k(\text{sg}(z_{n,t}))$. Everywhere $E_{n,t,k}$ enters the forward dynamics ($b_{n,t}, u_{n,t}, v_{n,t}$), it is wrapped in $\text{sg}(\cdot)$. Hence $\frac{\partial \mathcal{L}_{\text{task}}}{\partial \theta_k^{\text{ae}}} = \frac{\partial \mathcal{L}_{\text{ponder}}}{\partial \theta_k^{\text{ae}}} = \frac{\partial \mathcal{L}_{\text{balance}}}{\partial \theta_k^{\text{ae}}} = \mathbf{0}$. The sole remaining term is $\mathcal{L}_{\text{energy}}$:
  $$\nabla_{\theta_k^{\text{ae}}} \mathcal{L}_{\text{energy}} = \frac{1}{B T_{\max}} \sum_{n=1}^B \sum_{t=0}^{T_{\max}-1} \underbrace{\text{sg}(w_{n,t,k})}_{=\,0} \nabla_{\theta_k^{\text{ae}}} E_{n,t,k} = \mathbf{0}.$$
- **Path to $\theta_k^{\text{act}}$:** The action parameters $\theta_k^{\text{act}}$ appear *only* in $\Delta z_{n,t,k}$. Notice $\Delta z_{n,t,k}$ enters the graph in exactly two places:
  1. Epistemic conflict $C_{n,t}$ (and $\bar{\Delta}_{n,t}$), where $\Delta z_{n,t,k}$ is explicitly wrapped in $\text{sg}(\cdot)$, yielding $\frac{\partial C_{n,t}}{\partial \theta_k^{\text{act}}} = \mathbf{0}$.
  2. Workspace transition $z_{n,t+1} = \text{LN}(z_{n,t} + \eta_{n,t} \sum_{j=1}^K w_{n,t,j} \Delta z_{n,t,j})$. By the chain rule,
     $$\frac{\partial z_{n,t+1}}{\partial \Delta z_{n,t,k}} = J_{\text{LN}}\!\left(\tilde{z}_{n,t+1}\right) \cdot \eta_{n,t} \underbrace{w_{n,t,k}}_{=\,0} I_d = \mathbf{0}.$$
  Because $z_{n,0} = \text{Enc}_\theta(x_n)$ does not depend on $\theta_k^{\text{act}}$, by induction over $t = 0, \dots, T_{\max}-1$, we obtain $\frac{\partial z_{n,t+1}}{\partial \theta_k^{\text{act}}} = \mathbf{0}$ for every $t$. Since $\hat{y}_{n,m} = \text{Readout}_\phi(z_{n,m})$, $s_{n,t}$ depends only on $(z_{n,t}, b_{n,t}, u_{n,t}, C_{n,t}, \delta_{n,t})$ (all having zero derivative w.r.t. $\theta_k^{\text{act}}$), and $(v_{n,t}, w_{n,t}, p_{n,m})$ depend only on $(s_{n,t}, \text{sg}(E_{n,t}))$, it follows that all four loss terms have zero gradient w.r.t. $\theta_k^{\text{act}}$: $\nabla_{\theta_k^{\text{act}}} \mathcal{L} = \mathbf{0}$.

**Part 2 (Sparsemax Margin Condition):**
By Martins & Astudillo (ICML 2016, Prop. 1), for $v \in \mathbb{R}^K$, $\text{Sparsemax}(v)_k = \max(v_k - \tau(v), 0)$ where the threshold $\tau(v) = \frac{1}{|S|} \left(\sum_{i \in S} v_i - 1\right)$ over the active support $S = \{i : v_i > \tau(v)\}$ satisfies:
$$\tau(v) \ge \max_{i} v_i - 1 = v_{(1)} - 1.$$
(Proof of inequality: since $v_{(1)} \in S$ and $v_i > \tau(v)$ for all $i \in S$, we have $|S|\tau(v) + 1 = v_{(1)} + \sum_{i \in S \setminus \{(1)\}} v_i \ge v_{(1)} + (|S|-1)\tau(v)$, which rearranges directly to $\tau(v) \ge v_{(1)} - 1$.)
Applying this to $v_{t,i} = -E_i(z)/\tau_b + \alpha (W_{\text{arb}} s_t)_i$:
- For the in-manifold specialist $j$: $v_{(1)} \ge v_{t,j} \ge -\frac{\epsilon_{\text{in}}}{\tau_b} - \alpha M_{\text{arb}}$.
- For specialist $k$: $v_{t,k} \le -\frac{\Delta_{\text{cross}}}{\tau_b} + \alpha M_{\text{arb}}$.
Therefore:
$$v_{t,k} - \tau(v_t) \le v_{t,k} - (v_{(1)} - 1) \le -\frac{\Delta_{\text{cross}} - \epsilon_{\text{in}}}{\tau_b} + 2\alpha M_{\text{arb}} + 1 \le 0,$$
whenever $\frac{\Delta_{\text{cross}} - \epsilon_{\text{in}}}{\tau_b} \ge 1 + 2\alpha M_{\text{arb}}$. Hence $w_{t,k}(z) = \max(v_{t,k} - \tau(v_t), 0) = 0$ identically.

**Part 3 (Bounded Forgetting):**
Follows directly from Part (1) and Lipschitz continuity of $R_1$ with respect to the shared parameters $\Theta_{\text{shared}} = (\theta, \psi, \phi)$ when $\Theta_{\text{spec}, A_1}^{(2)} = \Theta_{\text{spec}, A_1}^{(1)}$. $\blacksquare$

### Honest Assumption & Edge-Case Audit (Prop. 1)
- **Enforced Bounded Arbitration ($M_{\text{arb}} = 1$):** In implementation (`bounded_arb=True`), the executive arbitration head outputs $\tanh(W_{\text{arb}} s_t)$, guaranteeing $\| \tanh(W_{\text{arb}} s_t) \|_\infty \le M_{\text{arb}} = 1$ by construction so the executive can refine routing without overriding a large bottom-up energy margin.
- **Virgin-Specialist Energy Barrier & Task-Boundary-Free Vigilance Recruitment (Phase 4 Finding):** On sequential continual tasks whose representations share positive cosine similarity (e.g., $\langle z^{(1)}, z^{(0)} \rangle / d > 0$, typical of real embeddings), a mature specialist trained on Task 0 has cross-task error $E_0(z^{(1)}) \approx 0.4\text{--}0.7$, whereas an unclaimed (virgin) specialist with small-initialized decoder outputs $\hat{z} \approx \mathbf{0}$ and thus $E_{\text{virgin}}(z^{(1)}) \approx 1.0 > E_0(z^{(1)})$. Without a recruitment prior, Task 0's specialist monopolizes Task 1 even though $E_0(z^{(1)}) \gg E_0(z^{(0)})$. Drawing directly from DP-Means (Kulis & Jordan, ICML 2012) and Adaptive Resonance Theory vigilance (Carpenter & Grossberg, 1987), each specialist tracks a non-trainable maturity buffer $N_k \leftarrow N_k + \text{mean}(w_{t,k}^2)$ with $\rho_k = \frac{N_k}{N_k + \nu} \in [0,1]$ and bids with $\tilde{E}_k(z_t) = \rho_k E_k(\text{sg}(z_t)) + (1 - \rho_k)(\varepsilon_{\text{vig}} + \delta_k)$ during training (while $u_t = \min_k E_k(\text{sg}(z_t))$ and inference always use raw $E_k$). Because $\tilde{E}_k$ is fully detached, **Part (1) exact zero-gradient isolation holds identically**, and any virgin specialist $j$ supplies $\epsilon_{\text{in}} = \varepsilon_{\text{vig}} + \delta_j$ in Part (2), automatically isolating mature specialist $k$ ($w_{t,k}=0$) whenever $\frac{\Delta_{\text{cross}} - \varepsilon_{\text{vig}}}{\tau_b} \ge 1 + 2\alpha$ — with zero task-boundary oracles.
- **Shared-layer drift warning (Reviewer Trap #3):** Proposition 1 does **not** claim zero forgetting for the shared encoder $\text{Enc}_\theta$, executive $U_\psi$, or readout $\text{Readout}_\phi$ when trained unconstrainedly across overlapping continual tasks! In continual learning suites (Suites 2A/2B), exact specialist freezing prevents specialist interference, while shared-layer drift determines residual forgetting (directly observable in Suite 2B Class-IL vs. Task-IL and cached frozen backbone features).
- **Optimizer caveat (AdamW momentum & weight decay):** Even when $\nabla_{\theta_k} \mathcal{L} = \mathbf{0}$, standard `AdamW(weight_decay > 0)` applies decoupled weight decay $\theta_k \leftarrow (1 - \eta \lambda_{\text{wd}})\theta_k$ and non-zero decayed first-moment momentum $m_{t-1}$ from prior tasks! For strict continual-learning isolation in practice, continual benchmarks use `ZeroGradPreservingAdam` (identically across EBN and all baselines), which skips momentum/step updates on parameter coordinates where `grad == 0`.
- **Warmup load balancing caveat:** During sequential continual learning (after Task 1), $\beta_b$ MUST be annealed to $0$ (or restricted to unused specialists), otherwise $\mathcal{L}_{\text{balance}}$ actively pushes Task 2 samples onto Task 1's specialists via $W_{\text{arb}} s_t$, potentially violating the margin condition in Part (2).

---

## Proposition 2: Honest Bidding Incentive Compatibility & No Encoder Collapse

### Statement
1. **(Zero Encoder Collapse & Zero Task-to-AE Leakage)** Under the composite objective $\mathcal{L}$:
   $$\nabla_{\theta_{\text{enc}}} \mathcal{L}_{\text{energy}} = \mathbf{0} \qquad \text{and} \qquad \nabla_{\theta_k^{\text{ae}}} \!\left(\mathcal{L}_{\text{task}} + \beta_p \mathcal{L}_{\text{ponder}} + \beta_b \mathcal{L}_{\text{balance}}\right) = \mathbf{0} \quad \forall k \in \{1,\dots,K\}.$$
   Consequently, neither can the encoder trivially shrink latent norms ($\|z_t\| \to 0$) to minimize $\mathcal{L}_{\text{energy}}$, nor can a specialist distort its autoencoder weights to inflate/deflate bids for task-loss gain (directly preventing the unconstrained linear-router *score co-adaptation* identified by Brogueira et al., 2026).
2. **(Amortized-EM Subspace Optimality & Incentive Compatibility)** Fix the workspace state distribution $p(z)$ and responsibility assignment $w_k(z) = \mathbb{E}[w_{t,k} \mid z_t = z]$ with non-zero mass $Z_k = \mathbb{E}[w_k(z)] > 0$. Consider a linear rank-$r$ bottleneck autoencoder ($r < d$): $e_k(z) = U_k^\top (z - \mu_k)$ and $d_k(h) = V_k h + \mu_k$ with $U_k, V_k \in \mathbb{R}^{d \times r}$. Define the responsibility-weighted mean and covariance:
   $$\mu_k^* = \frac{\mathbb{E}[w_k(z)\, z]}{Z_k}, \qquad \Sigma_k = \frac{\mathbb{E}[w_k(z)\,(z - \mu_k^*)(z - \mu_k^*)^\top]}{Z_k}.$$
   Then every global minimizer of the Amortized-EM energy objective $\mathcal{L}_{\text{energy}}(\theta_k^{\text{ae}}) = \frac{1}{d}\mathbb{E}[w_k(z)\|z - d_k(e_k(z))\|_2^2]$ satisfies:
   - $\mu_k = \mu_k^*$, and $V_k U_k^\top = P_{r,k}^*$, the orthogonal projection onto the top-$r$ eigenspace $\mathcal{V}_{r,k}^*$ of $\Sigma_k$ (unique whenever $\lambda_r(\Sigma_k) > \lambda_{r+1}(\Sigma_k)$).
   - At this optimum, the specialist's reconstruction energy is the exact normalized squared orthogonal distance to its assigned principal subspace:
     $$E_k^*(z) = \frac{1}{d}\left\|(I_d - P_{r,k}^*)(z - \mu_k^*)\right\|_2^2,$$
     with minimum expected weighted energy $\frac{Z_k}{d} \sum_{i=r+1}^d \lambda_i(\Sigma_k)$.
   - Any misrepresentation of specialist $k$'s competence subspace ($P \neq P_{r,k}^*$) strictly increases $\mathcal{L}_{\text{energy}}(\theta_k^{\text{ae}})$ whenever $\lambda_r(\Sigma_k) > \lambda_{r+1}(\Sigma_k)$, making **honest manifold reconstruction the unique strictly incentive-compatible equilibrium** of the M-step.

### Proof

**Part 1:**
In $\mathcal{L}_{\text{energy}} = \frac{1}{B T_{\max}} \sum_{n,t,k} \text{sg}(w_{n,t,k}) E_k(\text{sg}(z_{n,t}))$, every occurrence of $z_{n,t}$ and $w_{n,t,k}$ is behind $\text{sg}(\cdot)$. Thus $\theta_{\text{enc}}$ (as well as $\psi, \phi, \theta^{\text{act}}$) has no differentiable path from $\mathcal{L}_{\text{energy}}$, giving $\nabla_{\theta_{\text{enc}}} \mathcal{L}_{\text{energy}} = \mathbf{0}$. Conversely, as shown in Proposition 1 Part (1), $E_{n,t,k}$ is behind $\text{sg}(\cdot)$ everywhere outside $\mathcal{L}_{\text{energy}}$, yielding $\nabla_{\theta_k^{\text{ae}}}(\mathcal{L}_{\text{task}} + \beta_p \mathcal{L}_{\text{ponder}} + \beta_b \mathcal{L}_{\text{balance}}) = \mathbf{0}$.

**Part 2:**
Holding $w_k(z)$ fixed (the Amortized-EM M-step), define the tilted probability measure $d\tilde{\mathbb{P}}_k(z) = \frac{w_k(z)}{Z_k} d\mathbb{P}(z)$. Then:
$$\mathcal{L}_{\text{energy}}(\theta_k^{\text{ae}}) = \frac{Z_k}{d} \mathbb{E}_{\tilde{\mathbb{P}}_k}\!\left[\|z - \mu_k - V_k U_k^\top(z - \mu_k)\|_2^2\right].$$
Writing $A_k = V_k U_k^\top$ (a matrix of rank at most $r$) and $\bar{c}_k = (I_d - A_k)(\mu_k^* - \mu_k)$, the bias-variance decomposition yields:
$$\mathbb{E}_{\tilde{\mathbb{P}}_k}\!\left[\|(I_d - A_k)(z - \mu_k)\|_2^2\right] = \|\bar{c}_k\|_2^2 + \operatorname{tr}\!\left((I_d - A_k)\Sigma_k (I_d - A_k)^\top\right).$$
Setting $\mu_k = \mu_k^*$ eliminates $\|\bar{c}_k\|_2^2 \ge 0$. Letting $\Sigma_k^{1/2}$ be the symmetric PSD square root of $\Sigma_k$, the remaining trace equals $\|\Sigma_k^{1/2} - A_k \Sigma_k^{1/2}\|_F^2$. By the **Eckart–Young–Mirsky theorem**, the best rank-$r$ approximation to $\Sigma_k^{1/2}$ in Frobenius norm is $P_{r,k}^* \Sigma_k^{1/2}$, where $P_{r,k}^* = \sum_{i=1}^r u_i u_i^\top$ is the orthogonal projection onto the top-$r$ eigenvectors of $\Sigma_k$, achieving minimum error $\sum_{i=r+1}^d \lambda_i(\Sigma_k)$, and is unique up to basis rotation of $U_k, V_k$ whenever the spectral gap $\lambda_r(\Sigma_k) > \lambda_{r+1}(\Sigma_k)$ holds. $\blacksquare$

### Honest Assumption & Edge-Case Audit (Prop. 2)
- **Necessity of strict low-rank bottleneck ($r \ll d$):** If $r \ge d$, then $A_k = I_d$ is feasible, yielding $E_k^*(z) \equiv 0$ everywhere and destroying all manifold selectivity! Even if $r < d$ is larger than the intrinsic dimension of the union of all tasks, a single specialist can absorb the entire latent space. Thus $r \ll d$ (e.g., $r = \max(4, d//8)$ or $d//16$) is mathematically necessary.
- **Nonlinear autoencoders (`ae_nonlinear=True`):** With GELU bottlenecks, the M-step generalizes weighted PCA to a low-dimensional curved sub-manifold, where global uniqueness is replaced by local-minimum optimality (standard for nonlinear autoencoders / Amortized-EM).
- **Dead-specialist fixed point ($Z_k = 0$):** If $w_{t,k} = 0$ everywhere at initialization, $Z_k = 0$ and specialist $k$ receives zero EM updates forever. This formally justifies our Gate 1 training recipe: annealing $\tau_b$ ($2.0 \to 0.5$), adding initial warmup bid noise, and maintaining $\beta_b > 0$ during early epochs so every specialist obtains $Z_k > 0$ before sharpening.

---

## Proposition 3: Depth-Width Separation on Variable-Length Compositional Functions

### Statement
Let $\mathcal{F} = \{f_1, \dots, f_K\}$ be a finite family of $K$ primitive operators $f_k : \mathbb{R}^{d_0} \to \mathbb{R}^{d_0}$, each representable by a 2-layer ReLU/GELU residual block of width $m_0$, such that at least one primitive $f_{k^*}$ maps $[0, 1]$ onto $[0, 1]$ as a tent/sawtooth map with $2$ linear pieces (e.g., $t(u) = \min(2u, 2 - 2u)$ on a coordinate). Consider the variable-length compositional function class:
$$F_L(x, \pi_1, \dots, \pi_L) = (f_{\pi_L} \circ \dots \circ f_{\pi_1})(x), \qquad L \in \{1, 2, \dots, L_{\max}\}, \quad \pi_t \in \{1, \dots, K\}.$$

1. **(Constant-Parameter Constructive Realization by EBN):** There exists an EBN with $K$ specialists, latent dimension $d = \mathcal{O}(d_0 + K)$, and total parameter count $\mathcal{O}(K d m_0 + d^2)$ — **strictly independent of composition depth $L$** — that computes $F_L(x, \pi_1, \dots, \pi_L)$ exactly for **every** length $L \ge 1$ (including arbitrary $L_{\text{test}} > L_{\text{train}}$) in $T^* = L$ adaptive steps with FLOPs scaling linearly as $\mathcal{O}(L \cdot K d m_0)$.
2. **(Exponential Width Lower Bound for Fixed-Depth Open-Loop Networks):** Any fixed-depth $D$-layer open-loop feedforward ReLU network (or fixed-depth open-loop Top-$k$ MoE with $D$ layers and $K$ experts per layer) computing the $L$-fold composition $f_{k^*}^{\circ L}(x)$ (embedded in $F_L$ via $\pi_1 = \dots = \pi_L = k^*$) with $L_1$ error $< 1/8$ on $[0, 1]$ must have total number of neurons / width at least:
   $$W = \Omega\!\left(2^{\Omega(L / D)}\right)$$
   whenever $D = o(L)$. In particular, no fixed-depth, fixed-parameter open-loop network can extrapolate accuracy to arbitrarily large $L_{\text{test}} \gg D$.

### Proof

**Part 1 (Constructive Realization by EBN):**
Embed the workspace as $z_t = [x_t \| c_t] \in \mathbb{R}^{d_0 + K}$ (with $d = d_0 + K$ and layer normalization replaced by residual identity scaling or bounded-norm projection on a compact domain $\mathcal{X} \subset \mathbb{R}^{d_0}$; equivalently embed $x_t$ alongside a constant coordinate so $\text{LayerNorm}$ is invertible up to known scale on the sphere). At step $t$:
- Receive operator token $\pi_t \in \{1, \dots, K\}$ encoded as one-hot $e_{\pi_t} \in \mathbb{R}^K$ (or $\mathbf{0}$ for `EOS` at $t = L$).
- Set specialist $k$'s rank-$r$ autoencoder to reconstruct the subspace where the operator coordinates equal $e_k$ (exact zero error $E_k(z_t) = 0$ when $\pi_t = k$, and $E_j(z_t) \ge \frac{2}{d}$ for $j \neq k$).
- Choosing $\tau_b < \frac{2}{d}$ and $\alpha = 0$ (or small $\alpha$), Sparsemax yields exact one-hot selection $w_{t, k} = \mathbb{I}[k = \pi_t]$.
- Set specialist $k$'s action network to compute the residual $\Delta z_{t,k} = [f_k(x_t) - x_t \| \mathbf{0}]$ and executive step size $\eta_t \to 1$.
- Set executive halting head $\lambda_t$ to trigger ($\lambda_t \to 1$) on detecting the `EOS` token ($c_t = \mathbf{0}$), and stay off ($\lambda_t \to 0$) while $c_t \in \{e_1, \dots, e_K\}$.
Then after $L$ iterations, $z_L$ holds the exact state $F_L(x, \pi_1, \dots, \pi_L)$ and the executive halts at $T^* = L$, with parameter count $\mathcal{O}(K d m_0 + d^2)$ completely independent of $L$.

**Part 2 (Lower Bound via Telgarsky, COLT 2016):**
Consider the single-operator specialization $\pi_1 = \dots = \pi_L = k^*$ where $f_{k^*}$ applies the tent map $t(u) = \min(2u, 2-2u)$ on coordinate $1$. The $L$-fold composition $t^{\circ L}$ has $2^L$ alternating linear pieces crossing $1/2$ exactly $2^L$ times. By **Telgarsky (COLT 2016, `arXiv:1602.04485`, Theorem 1.1 & Lemma 3.2)**, a $D$-layer feedforward ReLU network of maximum width $W$ produces a piecewise-linear function with at most $(2W)^D$ linear pieces (and for a $D$-layer open-loop MoE with $K$ ReLU experts of width $W_{\text{exp}}$ per layer, at most $(2 K W_{\text{exp}})^D$ pieces across all routing regions). To achieve $L_1([0,1])$ approximation error $< 1/8$ against $t^{\circ L}$, the number of oscillations/pieces must be at least $2^{L - 2}$, forcing:
$$(2W)^D \ge 2^{L - 2} \implies W \ge \frac{1}{2} 2^{(L - 2)/D} = \Omega\!\left(2^{\Omega(L/D)}\right).$$
Whenever $D$ is fixed and $L_{\text{test}} \to \infty$, any fixed-parameter static network eventually fails. $\blacksquare$

### Honest Assumption & Edge-Case Audit (Prop. 3)
- **Expressivity vs. Optimization:** Proposition 3 proves *representational* separation (EBN *can* represent arbitrary depth $L$ with constant parameters, whereas fixed-depth V0/MoE *cannot*). It does **not** prove that SGD from random initialization is guaranteed to converge to the exact routing/halting solution — that is an empirical question tested directly in **Suites 1A and 1B**!
- **Comparison against Blind Looped (V1) and PonderNet:** Notice that a monolithic weight-tied looped network (V1 / PonderNet) *also* achieves $\mathcal{O}(1)$ depth-independent parameters for single-law iteration $f_{k^*}^{\circ L}$ (which is why Deep Thinking works on uniform mazes/prefix sums!). Where EBN separates from V1/PonderNet is (a) **modular routing across $K$ heterogeneous operators** without cross-operator interference (Suites 1A, 3) and (b) **adaptive depth halting driven by $(u_t, C_t, \delta_t)$** rather than a fixed loop budget $T$.

---

## Proposition 4: Split Conformal Coverage & Anti-Collapse TTA Gating Condition

Let a trained EBN with frozen parameters $\Theta$ produce deterministic predictions $\hat{y}(x) = \hat{y}_{T^*(x)}(x)$ (or class probabilities $\hat{\pi}(x) \in \Delta^{C-1}$) and the internal **metacognitive uncertainty score** evaluated at the deterministic halting step $T^*(x)$:
$$S(x) = u_{T^*(x)}(x) + \gamma\, C_{T^*(x)}(x) \ge 0, \qquad \gamma \ge 0.$$

### Statement

#### Part A (Finite-Sample Split Conformal Prediction Guarantee)
Let $\mathcal{D}_{\text{cal}} = \{(X_i, Y_i)\}_{i=1}^{n}$ be a calibration set strictly disjoint from the training data used to fit $\Theta$ (and any hyperparameters $\gamma, \sigma_0, \kappa > 0$), and assume $(X_1, Y_1), \dots, (X_n, Y_n), (X_{\text{test}}, Y_{\text{test}})$ are **exchangeable**. Define the metacognitively difficulty-scaled nonconformity score:
- **Regression:** $s_{\text{reg}}(x, y) = \dfrac{|y - \hat{y}(x)|}{\sigma_0 + \kappa S(x)}$.
- **Classification:** $s_{\text{cls}}(x, y) = \dfrac{1 - \hat{\pi}_y(x)}{\sigma_0 + \kappa S(x)}$ (equivalently, temperature-scaled LAC/APS using $\tau(x) = \tau_0(1 + \kappa S(x))$).

Let $\hat{q}_{1-\alpha}$ be the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile of $\{s(X_i, Y_i)\}_{i=1}^n$, and define the prediction set $\mathcal{C}(x) = \{y : s(x, y) \le \hat{q}_{1-\alpha}\}$. Then:
1. **(Marginal Coverage):** For any $\alpha \in (0, 1)$ and any unknown joint distribution $P_{X, Y}$,
   $$\mathbb{P}\!\left(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})\right) \ge 1 - \alpha.$$
   Moreover, if the scores $s(X_i, Y_i)$ have a continuous distribution (zero ties almost surely), then
   $$\mathbb{P}\!\left(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})\right) \le 1 - \alpha + \frac{1}{n + 1}.$$
2. **(Adaptive Set Monotonicity):** For any fixed prediction confidence, the effective inclusion radius $\hat{q}_{1-\alpha}(\sigma_0 + \kappa S(x))$ is strictly non-decreasing in $S(x)$: confident on-manifold inputs ($u_{T^*}, C_{T^*}$ small) receive tighter intervals/smaller sets, while ambiguous/off-manifold inputs ($u_{T^*}$ or $C_{T^*}$ large) automatically widen their sets.

#### Part B (Anti-Collapse Gating Condition for Entropy-Minimization TTA)
Consider online test-time adaptation (TTA) updating a subset of adaptation parameters $\varphi$ (e.g., normalization affine parameters or readout head) on a stream of test mini-batches $\mathcal{B}_m \sim P_{\text{test}}$ using Shannon entropy minimization $\mathcal{L}_{\text{ent}}(x; \varphi) = H(\hat{\pi}(x; \varphi)) = -\sum_c \hat{\pi}_c \log \hat{\pi}_c$ (TENT; Wang et al., ICLR 2021).
Define **Metacognitively-Gated TTA** with threshold $\tau_S > 0$ (calibrated as an in-distribution quantile of $S(x)$ on $\mathcal{D}_{\text{cal}}$):
$$\varphi_{m+1} = \varphi_m - \eta_{\text{tta}} \, \frac{1}{|\mathcal{B}_m|} \sum_{x \in \mathcal{B}_m} \mathbb{I}\!\left[S(x) \le \tau_S\right] \nabla_\varphi H\!\left(\hat{\pi}(x; \varphi_m)\right).$$

Assume:
1. **(Smoothness & Bounded Entropy Gradient):** $\mathcal{L}_{\text{true}}(\varphi) = \mathbb{E}_{(x,y)\sim P_{\text{test}}}[\ell_{\text{CE}}(\hat{\pi}(x;\varphi), y)]$ is $L$-smooth in $\varphi$, and $\|\nabla_\varphi H(\hat{\pi}(x; \varphi))\|_2 \le G$ for all $x$.
2. **(Positive Alignment on the Accepted Manifold Slice):** On the accepted region $\mathcal{A} = \{x : S(x) \le \tau_S\}$ (with acceptance mass $p_{\mathcal{A}} = \mathbb{P}(x \in \mathcal{A})$), the expected entropy gradient aligns positively with the true risk gradient:
   $$\mathbb{E}\!\left[\left\langle \nabla_\varphi \mathcal{L}_{\text{true}}(\varphi_m),\, \nabla_\varphi H(\hat{\pi}(x; \varphi_m)) \right\rangle \,\middle|\, x \in \mathcal{A}\right] \ge \mu_{\mathcal{A}} \|\nabla_\varphi \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2 \quad (\mu_{\mathcal{A}} > 0).$$

Then:
1. **(Severe OOD / Pure-Corruption Zero-Drift Protection):** On any severely corrupted or pure-OOD batch where $S(x) > \tau_S$ for all $x \in \mathcal{B}_m$, we have $\varphi_{m+1} = \varphi_m$ **identically** — completely preventing single-class entropy collapse!
2. **(Per-Step Drift Bound & Expected Risk Descent):** On any mixed batch with accepted fraction $\hat{p}_m = \frac{1}{|\mathcal{B}_m|}\sum_{x \in \mathcal{B}_m} \mathbb{I}[S(x) \le \tau_S]$, parameter drift is bounded by $\|\varphi_{m+1} - \varphi_m\|_2 \le \eta_{\text{tta}} \hat{p}_m G$. Furthermore, for any mini-batch size $|\mathcal{B}_m| \ge 1$, when $0 < \eta_{\text{tta}} < \frac{2 \mu_{\mathcal{A}} \|\nabla \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2}{L G^2}$ (and up to $\frac{2 \mu_{\mathcal{A}} \|\nabla \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2}{L p_{\mathcal{A}} G^2}$ in the large-batch limit), the expected single-step change in true population risk is strictly negative:
   $$\mathbb{E}\!\left[\mathcal{L}_{\text{true}}(\varphi_{m+1}) - \mathcal{L}_{\text{true}}(\varphi_m)\right] \le -\eta_{\text{tta}} p_{\mathcal{A}} \mu_{\mathcal{A}} \|\nabla_\varphi \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2 + \frac{L}{2}\eta_{\text{tta}}^2 p_{\mathcal{A}} G^2 < 0.$$

### Proof

**Part A (Split Conformal Prediction):**
Because $\Theta$, $\gamma$, $\sigma_0$, $\kappa$, and the deterministic early-exit/halting rule $T^*(x)$ are fixed solely using $\mathcal{D}_{\text{train}}$ (independent of $\mathcal{D}_{\text{cal}}$ and $(X_{\text{test}}, Y_{\text{test}})$), the map $(x, y) \mapsto s(x, y)$ is a fixed measurable function independent of the ordering of $\{(X_1, Y_1), \dots, (X_n, Y_n), (X_{\text{test}}, Y_{\text{test}})\}$. Since any fixed measurable function applied componentwise to an exchangeable sequence preserves exchangeability, the scalar random variables
$$R_1 = s(X_1, Y_1), \dots, R_n = s(X_n, Y_n), R_{n+1} = s(X_{\text{test}}, Y_{\text{test}})$$
are exchangeable. By standard Split Conformal Prediction rank theory (Lei et al., JASA 2018, Theorem 2.2; Angelopoulos & Bates, 2023, Theorem 1), letting $R_{(1)} \le \dots \le R_{(n)}$ denote the order statistics of $\{R_1, \dots, R_n\}$ and $k = \lceil (n+1)(1-\alpha) \rceil$:
$$Y_{\text{test}} \in \mathcal{C}(X_{\text{test}}) \iff R_{n+1} \le R_{(k)},$$
which holds if and only if $R_{n+1}$ is among the $k$ smallest values of $\{R_1, \dots, R_{n+1}\}$. By exchangeability, the rank of $R_{n+1}$ is uniformly distributed over $\{1, \dots, n+1\}$ (with ties only increasing $\mathbb{P}(R_{n+1} \le R_{(k)})$), yielding:
$$\mathbb{P}(Y_{\text{test}} \in \mathcal{C}(X_{\text{test}})) \ge \frac{k}{n+1} = \frac{\lceil (n+1)(1-\alpha) \rceil}{n+1} \ge 1 - \alpha,$$
and under continuous score distributions (zero ties a.s.), $\mathbb{P}(R_{n+1} \le R_{(k)}) = \frac{k}{n+1} \le \frac{(n+1)(1-\alpha) + 1}{n+1} = 1 - \alpha + \frac{1}{n+1}$. Monotonicity of $\hat{q}_{1-\alpha}(\sigma_0 + \kappa S(x))$ is immediate since $\hat{q}_{1-\alpha} \ge 0$ and $\kappa > 0$.

**Part B (Anti-Collapse TTA Gating):**
1. If $S(x) > \tau_S$ for all $x \in \mathcal{B}_m$, then $\mathbb{I}[S(x) \le \tau_S] = 0$ for all $x \in \mathcal{B}_m$, so $\Delta \varphi_m = \mathbf{0}$ and $\varphi_{m+1} = \varphi_m$.
2. By the triangle inequality, $\|\varphi_{m+1} - \varphi_m\|_2 \le \frac{\eta_{\text{tta}}}{|\mathcal{B}_m|} \sum_{x \in \mathcal{B}_m} \mathbb{I}[S(x) \le \tau_S] \|\nabla_\varphi H(\hat{\pi}(x; \varphi_m))\|_2 \le \eta_{\text{tta}} \hat{p}_m G$.
3. By $L$-smoothness of $\mathcal{L}_{\text{true}}$, letting $g_m = \frac{1}{|\mathcal{B}_m|}\sum_{x \in \mathcal{B}_m} \mathbb{I}[S(x) \le \tau_S] \nabla_\varphi H(\hat{\pi}(x; \varphi_m))$:
   $$\mathcal{L}_{\text{true}}(\varphi_{m+1}) - \mathcal{L}_{\text{true}}(\varphi_m) \le -\eta_{\text{tta}} \langle \nabla \mathcal{L}_{\text{true}}(\varphi_m), g_m \rangle + \frac{L}{2}\eta_{\text{tta}}^2 \|g_m\|_2^2.$$
   Taking expectations over $\mathcal{B}_m$ (note $\mathbb{E}[\|g_m\|_2^2] \le \mathbb{E}[\hat{p}_m^2] G^2 \le p_{\mathcal{A}} G^2$ — or with large batch size $p_{\mathcal{A}}^2 G^2 + \frac{p_{\mathcal{A}}(1-p_{\mathcal{A}})}{|\mathcal{B}_m|} G^2 \le p_{\mathcal{A}} G^2$):
   $$\mathbb{E}\!\left[\mathcal{L}_{\text{true}}(\varphi_{m+1}) - \mathcal{L}_{\text{true}}(\varphi_m)\right] \le -\eta_{\text{tta}} p_{\mathcal{A}} \mu_{\mathcal{A}} \|\nabla \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2 + \frac{L}{2}\eta_{\text{tta}}^2 p_{\mathcal{A}} G^2,$$
   which is strictly negative for $0 < \eta_{\text{tta}} < \frac{2 \mu_{\mathcal{A}} \|\nabla \mathcal{L}_{\text{true}}(\varphi_m)\|_2^2}{L G^2}$ (and notice the tighter variance-reduced factor $p_{\mathcal{A}}^2 G^2$ in the infinite-batch limit). Contrast this with **ungated TENT** ($\tau_S = \infty$): when high-$S(x)$ off-manifold samples carry wrong, overconfident pseudo-labels, their inner product $\langle \nabla \mathcal{L}_{\text{true}}, \nabla H \rangle < 0$ is **negative**, flipping the first-order descent term positive and driving irreversible collapse toward a constant-class degenerate solution $H(\hat{\pi}) \equiv 0$. $\blacksquare$

### Honest Assumption & Edge-Case Audit (Prop. 4)
- **Covariate Shift Breakage of Conformal Coverage:** Under distribution shift (e.g., CIFAR-10-C corruptions in Suite 4B), exchangeability between $\mathcal{D}_{\text{cal}}$ (clean) and $X_{\text{test}}$ (corrupted) **does not hold**, so theoretical coverage $\ge 1-\alpha$ is guaranteed *strictly in-distribution*! Under shift, our theoretical contribution is that $S(x) = u_{T^*} + \gamma C_{T^*}$ operates in the latent manifold space rather than relying solely on overconfident softmax outputs, yielding empirically stronger OOD detection (higher AUROC) and better coverage retention under corruption (verified in Suite 4B).
- **TTA Alignment Assumption:** Positive gradient alignment $\mu_{\mathcal{A}} > 0$ on $\{S(x) \le \tau_S\}$ is a **domain-dependent empirical assumption** (it relies on low-$S(x)$ samples having accurate pseudo-labels). Moreover, in Suite 4B we explicitly test our $(u_{T^*}, C_{T^*})$ gate not only against ungated TENT (Wang et al., 2021) but also against an output-entropy-filtered EATA-style baseline (Niu et al., 2022) to isolate the exact empirical gain of representation-level manifold + conflict gating over softmax-entropy gating!
- **Note on Exact TTA Drift Variance:** In finite mini-batches of size $|\mathcal{B}_m|$, $\mathbb{E}[\|g_m\|_2^2] \le \mathbb{E}[\hat{p}_m^2] G^2 \le p_{\mathcal{A}} G^2$ (since $\hat{p}_m \in [0, 1] \implies \hat{p}_m^2 \le \hat{p}_m$); using the exact finite-batch upper bound $p_{\mathcal{A}} G^2$ ensures the descent step-size condition $\eta_{\text{tta}} < \frac{2\mu_{\mathcal{A}}\|\nabla \mathcal{L}_{\text{true}}\|_2^2}{L G^2}$ holds even for **wild micro-batches** ($|\mathcal{B}_m| = 1$ or $4$)!

---

## Summary Table of Programmatically Audited Invariants

| Theoretical Invariant | Proposition | Verification Test | Status |
| :--- | :---: | :--- | :---: |
| Sparsemax exact zeros, simplex sum, shift invariance, knockout mask | Prop. 1 | `test_sparsemax_simplex_and_exact_zeros` | Verified |
| Sparsemax backward exact Jacobian (`gradcheck`, float64) & exact 0 outside support | Prop. 1 | `test_sparsemax_gradcheck_and_zero_grad_outside_support` | Verified |
| Truncated PonderNet $\sum p_t = 1$, $\text{KL} \ge 0$, $\text{KL} = 0$ at $\lambda_t \equiv \lambda_p$ | Sec. 0 | `test_pondernet_halting_and_kl_properties` | Verified |
| Exact `0.0` gradient on inactive specialist action & AE params (natural Sparsemax + knockout) | Prop. 1 | `test_proposition1_exact_zero_gradient_isolation_vector_ebn` & `_grid_ebn` | Verified |
| Exact `0.0` gradient on encoder from $\mathcal{L}_{\text{energy}}$ & on AEs from $\mathcal{L}_{\text{task}}+\mathcal{L}_{\text{ponder}}+\mathcal{L}_{\text{balance}}$ | Prop. 2 | `test_proposition2_no_encoder_collapse_and_no_task_to_ae_leak` | Verified |
| Zero-init FiLM exact identity at initialization & V2–V5 ablation integrity | Sec. 0 | `test_zero_init_film_identity_and_ablation_modes` | Verified |
| Deterministic early-exit equivalence (`pred_halted`, `T*`, `S(x)`) | Prop. 4 | `test_early_exit_matches_full_unroll_halted_prediction` | Verified |
