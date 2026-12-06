# JEPA Research Notes & Formulation Mapping

## 1. Source Paper Summary

The attached paper in `papers/2606.00133v1.pdf` is:

> **Zidan et al. (2026)**, *"World Models: A Comprehensive Survey of Architectures, Methodologies, Reasoning Paradigms, and Applications"*, arXiv:2606.00133v1.

Because the attached PDF is a comprehensive survey rather than a single standalone JEPA paper, we ground our implementation faithfully in **both** the survey's treatment of JEPA / representation-space world models (Sections 2.4, 3.1.4, 3.2.4, 3.4.1, 3.4.6, 3.5.3, 4.5, 5.1, 6.1, 6.5) **and** the canonical I-JEPA (Assran et al., 2023 [39]), V-JEPA (Bardes et al., 2024 [57/268]), and action-conditioned V-JEPA 2-AC (Assran et al., 2025 [12/58]) formulations that the survey cites.

### Core Mechanisms from the Paper

1. **Prediction in Abstract Representation Space (No Decoder / No Pixel Reconstruction)**
   - Survey Sections 2.4 & 3.1.4 (Eq. 11): Following LeCun (2022) [5], JEPA avoids pixel-level reconstruction (which wastes capacity on task-irrelevant perceptual noise and induces mode-averaging blurriness) and instead predicts future/masked representations directly in embedding space:
     $$\hat{z}_{t+1} = \text{predictor}_\phi(z_t, a_t), \qquad z^{\text{target}}_{t+1} = \text{enc}_{\bar{\theta}}(o_{t+1})$$
   - No observation decoder is used; the predictive loss operates strictly in latent space.

2. **Asymmetric Context / EMA Target Encoders & Collapse Prevention**
   - Survey Sections 2.4, 3.1.4, 3.4.1: Predicting latent targets from learned latents carries a fundamental risk of **latent-space collapse** (mapping all observations to a constant vector so prediction error becomes trivially zero) and **representation drift**.
   - I-JEPA [39] and V-JEPA [57] prevent collapse via:
     - An online **context encoder** $f_\theta$ trained by gradient descent.
     - A **target encoder** $f_{\bar{\theta}}$ maintained as an **Exponential Moving Average (EMA)** of $f_\theta$ with momentum schedule $\tau \in [0.996, 1.0]$ and **stop-gradient** on its outputs.
     - Layer-normalization of target embeddings prior to computing the prediction error.
   - Survey Section 3.4.1 also notes **VICReg** [97] (variance-invariance-covariance regularization) as a non-contrastive collapse-prevention mechanism enforcing minimum per-dimension variance across a batch.

3. **Masked Latent Prediction (I-JEPA / V-JEPA)**
   - Survey Sections 3.4.1, 4.5, 6.1 (Table 4): I-JEPA masks spatial blocks of image patches and uses a lightweight transformer predictor conditioned on positional mask tokens to predict the target encoder's representations of the masked blocks from visible context patches. V-JEPA extends this to masked spatiotemporal blocks in video.

4. **Action-Conditioned Predictive World Models (V-JEPA 2-AC, SPR, EfficientZero)**
   - Survey Sections 3.4.1, 3.4.6, 3.5.3, 6.5: V-JEPA 2-AC [12] conditions the latent predictor on actions to forecast future representations over a horizon for control/planning. Similarly, SPR [55/95] and EfficientZero [102] show in RL that multi-step self-supervised latent consistency losses ($\mathcal{L}_{\text{cons}} = \| g_\phi(z_t, a_t) - \text{sg}[f_{\bar{\theta}}(o_{t+1})] \|$) densify dynamics learning under sparse rewards and improve sample efficiency.

5. **Imagination for Decision-Making & Objective Alignment**
   - Survey Sections 5.1 (Fig. 2), 5.2, 3.4.7: A central theme of the survey is **objective mismatch** [106] (purely self-supervised prediction may not automatically preserve reward-critical structure) and **compounding error** over long rollouts. Short-horizon rollouts ($H$ small, e.g., $H=4$) and joint or hybrid training (combining predictive latent learning with RL value/policy optimization) mitigate both issues.

---

## 2. Exact Architecture of Agent B (JEPA) in `maze_jepa`

To ensure a fair head-to-head comparison isolating the JEPA objective (not backbone differences), Agent B uses the **exact same `PatchTokenizer` and Pre-LN Transformer blocks** as Agent A (Pure Transformer):

1. **Tokenizer (identical to Agent A)**:
   - Splits the `9x9xC` egocentric window into `9` non-overlapping `3x3` patches (linearly projected to $d_{\text{model}}$, zero convolutions) plus `1` scalar/summary token (`12 -> d_model`).
   - Adds learned spatial positional embeddings (`10` slots) and learned temporal positional embeddings (`K` steps).

2. **Context Encoder $f_\theta$**:
   - Causal Pre-LN Transformer over the sliding window of $K=16$ timesteps (`160` tokens, block-causal across timesteps so all 10 tokens at step $t$ attend to all tokens at steps $\le t$).
   - Outputs per-step summary latent $z_t \in \mathbb{R}^{d_{\text{model}}}$ (from the step-$t$ summary token) and spatial patch latents $p_t \in \mathbb{R}^{9 \times d_{\text{model}}}$.

3. **Target Encoder $f_{\bar{\theta}}$**:
   - Identical architecture to $f_\theta$ (including tokenizer), initialized as an exact copy of $f_\theta$ with `requires_grad = False`.
   - Updated after every optimizer step via EMA:
     $$\bar{\theta} \leftarrow \tau_k \bar{\theta} + (1 - \tau_k) \theta$$
     with cosine momentum schedule $\tau_k$ increasing from `0.996` to `1.0` over training.

4. **Action-Conditioned Predictor $g_\phi$**:
   - Lightweight Pre-LN Transformer (`1` layer by default so trainable parameter count of $f_\theta + g_\phi + \text{heads}$ matches Agent A within `< 10%`).
   - **Temporal prediction mode**: Given latent history $z_{t-k..t}$ (last $k_{\text{ctx}}$ step latents, default $4$) and future actions $a_t, \dots, a_{t+H-1}$ (default $H=4$), builds action-conditioned query tokens (`action_embed(a_{t+h}) + horizon_pos_embed(h)`) and causally predicts $\hat{z}_{t+1}, \dots, \hat{z}_{t+H}$.
   - **Spatial block-masking mode (switchable via `use_spatial_masking`)**: On the current step's `3x3` patch grid, samples a contiguous `2x2` target block (`4` masked patches, `44.4%` mask ratio). Feeds only the `5` visible patches + scalar token (for the current step) with past context into $f_\theta$, then passes visible patch embeddings + learned `[MASK]` query tokens (with spatial positional embeddings) into $g_\phi$'s spatial prediction path to predict the target encoder's masked patch latents $\bar{p}_{t, m}$.

5. **JEPA Loss (Strictly No Reconstruction)**:
   - Target latents are LayerNorm-normalized and stop-gradiented (`sg[LN(z_bar)]`).
   - **Temporal latent prediction loss**: Smooth-L1 (configurable to L2) over valid future steps (masked at episode boundaries so transitions never cross resets):
     $$\mathcal{L}_{\text{temp}} = \frac{1}{|M_{\text{valid}}|} \sum_{(t, h) \in M_{\text{valid}}} \text{SmoothL1}\!\left(\hat{z}_{t+h}, \text{sg}\!\left[\text{LN}(\bar{z}_{t+h})\right]\right)$$
   - **Spatial masked prediction loss** (when `use_spatial_masking: true`):
     $$\mathcal{L}_{\text{spatial}} = \frac{1}{|M_{\text{mask}}|} \sum_{m \in M_{\text{mask}}} \text{SmoothL1}\!\left(\hat{p}_{t, m}, \text{sg}\!\left[\text{LN}(\bar{p}_{t, m})\right]\right)$$
   - **Collapse-prevention safety net (VICReg variance + optional covariance)**:
     $$\mathcal{L}_{\text{var}} = \frac{1}{D} \sum_{d=1}^D \max\!\left(0,\; \gamma_{\text{std}} - \sqrt{\text{Var}(z_{:, d}) + \epsilon}\right)$$
     with small default weight `vicreg_var_weight = 0.05` (and `gamma_std = 1.0`).
   - **Combined objective**:
     $$\mathcal{L}_{\text{jepa}} = \mathcal{L}_{\text{temp}} + \alpha_{\text{spatial}} \mathcal{L}_{\text{spatial}} + \beta_{\text{var}} \mathcal{L}_{\text{var}}$$
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{ppo}} + \lambda_{\text{jepa}} \mathcal{L}_{\text{jepa}}$$
     with default $\lambda_{\text{jepa}} = 1.0$.

6. **Policy & Cheap Latent "Imagination" Feature**:
   - At action-selection time, $g_\phi$ performs a fast parallel 1-step counterfactual rollout from context latents $z_{t-k..t}$ for all $6$ candidate discrete actions $a \in \{0,\dots,5\}$ simultaneously (each candidate action token attends to the context history and itself, yielding $\hat{z}_{t+1}^{(0)}, \dots, \hat{z}_{t+1}^{(5)}$ in a single tiny forward pass).
   - A lightweight learned aggregator compresses these 6 imagined next-state latents into an imagination summary vector $u_t \in \mathbb{R}^{d_{\text{model}}}$.
   - Actor and critic heads read $\text{concat}(z_t, u_t)$.
   - In the **frozen-representation ablation** (`stop_rl_grad_to_encoder: true`), $\text{concat}(z_t, u_t)$ is detached before the actor and critic heads so $f_\theta$ and $g_\phi$ learn exclusively from $\mathcal{L}_{\text{jepa}}$.

---

## 3. Documented Deviations from Original I-JEPA / V-JEPA 2

To adapt JEPA from large-scale offline image/video pretraining to online reinforcement learning in a small partially observable `9x9` grid world, we make and explicitly document the following adaptations:

| Aspect | Original I-JEPA / V-JEPA 2 | Our Grid-World RL Adaptation | Rationale |
|---|---|---|---|
| **Training regime** | Offline self-supervised pretraining on millions of images/videos, followed by frozen linear probing or offline action-conditioned post-training (V-JEPA 2-AC) | Online joint training $\mathcal{L}_{\text{ppo}} + \lambda \mathcal{L}_{\text{jepa}}$ from PPO rollout trajectories (plus a `--freeze_encoder` ablation separating RL grads from JEPA) | Online RL generates non-stationary trajectories as the policy improves; joint training avoids objective mismatch (Survey Section 3.4.7 / 5.1.4). |
| **Spatial patch grid** | $14 \times 14$ or $16 \times 16$ patches on $224 \times 224$ RGB images with multiple random multi-block targets | $3 \times 3$ patches (`9` tokens) on a `9x9x6` egocentric binary/symbolic grid, masking one contiguous `2x2` block (`4/9` patches) | `9x9` has only `9` patches; a single `2x2` contiguous block preserves spatial locality while leaving `5` visible context patches (`55.6%`). |
| **Multimodal scalar input** | Pure vision (I-JEPA/V-JEPA) or vision + robot proprioception (V-JEPA 2-AC) | Vision patches + `1` scalar token (ammo, facing, prev action, steps remaining) | Analogous to V-JEPA 2-AC proprioception; necessary for partial observability and ammo tracking. |
| **Encoder depth & size** | ViT-L / ViT-H (300M–1.2B params) | Compact Pre-LN Transformer ($d=64$ or $128$, `3` encoder layers + `1` predictor layer, $<1\text{M}$ params) | Matched within `<10%` trainable parameters to Agent A for fair comparison and fast online PPO updates. |
| **Decision-time planning** | V-JEPA 2-AC uses Cross-Entropy Method (CEM) trajectory optimization over continuous robot actions | Parallel 1-step counterfactual imagination over all `6` discrete actions fed into PPO actor-critic heads | Amortizes lookahead into a fast single-pass neural policy suitable for 64-env vectorized online RL without slow search loops. |
| **Episode boundary masking** | Continuous video clips without terminal resets | Explicit validity mask over horizon $h=1..H$ zeroing temporal JEPA loss across `done` boundaries | Prevents the predictor from trying to predict an unrelated newly generated maze after death/win/timeout. |
| **Collapse safety net** | Pure EMA + stop-grad + LayerNorm | EMA + stop-grad + LayerNorm **plus** configurable VICReg variance floor (`vicreg_var_weight = 0.05`) | Online RL batches have smaller diversity early in training; a mild variance floor prevents early collapse without altering the non-reconstructive objective. |
