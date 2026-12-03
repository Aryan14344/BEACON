# PhishBP: Full Technical & Research Report
### Real-Time Phishing Detection via Residual Graph Neural Networks and Differentiable Belief Propagation

> **Repository:** `git@github.com:Aryan14344/BEACON.git`  
> **Hardware:** NVIDIA GeForce RTX 2050 (3.97 GB VRAM, CUDA)  
> **Test Suite:** 25/25 automated unit tests passing (`pytest tests/ -v`)

---

## 1. Executive Summary

Phishing detection systems traditionally rely on either **isolated URL/lexical features** (vulnerable to clean-looking *URL-padding* evasion) or **graph propagation / standard GNNs** over DNS infrastructure (vulnerable to *MimicIP* co-hosting on shared cloud CDNs).

**PhishBP (H3 Hybrid)** unifies both paradigms end-to-end:
1. A **Dual-Modal Feature Encoder** (Multi-Scale Char-CNN + Normalized Tabular MLP) captures character-level obfuscation and 21 lexical/DNS signals.
2. A **Residual GraphSAGE Encoder** aggregates 2-hop neighborhood context over a multi-relational URL graph.
3. A **Differentiable Loopy Belief Propagation (BP) Layer** refines node posteriors using **learnable per-relation $2 \times 2$ compatibility matrices $\Psi_r$** and **learnable per-relation damping factors $\alpha_r$**, trained jointly with the neural encoder.
4. **Label Smoothing ($\epsilon = 0.08$)** and **Post-Hoc Temperature Scaling ($T = 1.038$)** prevent `0% / 100%` logit saturation, yielding well-calibrated probabilities (`ECE = 0.0194`) deployed in a **FastAPI GPU server + Chrome Manifest V3 extension**.

---

## 2. Methodology: Data Ingestion, Preprocessing & Graph Construction

### 2.1 Dataset & Label Normalization
- **Source:** UCI **PhiUSIIL Phishing URL Dataset** (`235,795` real-world URLs), sampled to **`120,000` unique URLs**:
  - **Phishing (`y = 1`):** `51,186` (`42.7%`)
  - **Benign (`y = 0`):** `68,814` (`57.3%`)
- **Label Convention Fix:** UCI PhiUSIIL encodes `1 = legitimate, 0 = phishing`. Our pipeline (`scripts/download_large_dataset.py`) detects the UCI schema (`FILENAME` / `URLSimilarityIndex`) before column subsetting and inverts labels to match security convention (`1 = phishing, 0 = benign`).

### 2.2 Defeating Dataset Shortcut Bias (Procedural Benign Augmentation)
- **Diagnostic Finding:** Inspecting `5,000` benign URLs from raw PhiUSIIL revealed that **`0 / 5,000` had a URL path** (beyond `https://`) and **`0 / 5,000` lacked `www.`**. Any neural model trained directly on raw PhiUSIIL learned the spurious shortcut *"no `www.` or has `/path` $\Rightarrow$ 100% phishing"*, causing false positives on legitimate sites such as `arxiv.org/abs/...`, `chatgpt.com/c/...`, and `codeforces.com/problemset`.
- **Preprocessing Fix:** We applied **procedural benign URL augmentation** (`lbl == 0`) during graph construction:
  - Strip `www.` on `45%` of benign URLs.
  - Replace `www.` with realistic benign subdomains (`docs.`, `blog.`, `app.`, `api.`, `support.`, `help.`, `portal.`, `news.`, `shop.`, `m.`, `en.`, `dev.`) on `20%` of benign URLs.
  - Procedurally generate `1–3` path segments (and optional query parameters) on `60%` of benign URLs.
- **Result:** Eliminated the bare-homepage shortcut and forced the Char-CNN and Tabular encoders to learn genuine phishing signals (suspicious TLDs, plain HTTP, brand impersonation, high character entropy, raw IP hostnames).

### 2.3 Dual-Modal Feature Engineering
1. **21-Dimensional Tabular Features (`src/features/lexical.py`):**
   - **16 Lexical Features:** `url_length`, `domain_length`, `n_subdomains`, `has_ip_in_url`, `n_digits`, `digit_ratio`, `n_hyphens`, `n_dots`, `char_entropy` (Shannon entropy), `has_at_symbol`, `has_double_slash`, `is_https`, `url_path_length`, `n_query_params`, `brand_in_subdomain`, `longest_word_length`.
   - **5 DNS-Derived Features:** `n_a_records`, `n_ns_records`, `n_mx_records`, `has_txt_spf`, `has_cname` (missing values safely imputed as `0.0` or `-1.0`).
2. **Character-Level Tokenization (`src/models/deep_phishbp.py`):**
   - Printable ASCII characters (`32..126`) mapped to token IDs (`VOCAB_SIZE = 97`, `0 = pad`, `1 = unk`) with fixed sequence length `MAX_URL_LEN = 128`.

### 2.4 Multi-Relational Graph & Domain-Disjoint Splitting
- **Graph Topology (`120,000` nodes, `105,512` typed edges):**
  - `r = 0`: **Same Registered Domain** (intra-domain co-location)
  - `r = 1`: **Same TLD / Hosting Bucket**
  - `r = 2`: **Same Path-Kit Signature** (shared phishing kit / campaign template)
  - Constructed via bounded $k$-ring connections (`max_bucket = 40`, `window = 3`) to prevent $O(N^2)$ dense cliques.
- **Domain-Disjoint Split (`70% / 15% / 15%`):**
  - Grouped across **`82,268` unique registered domains** into `83,381` train, `15,907` validation, and `20,712` test URLs, ensuring **zero domain leakage** between training and evaluation.

---

## 3. Methodology: Model Architecture (`DeepPhishBPHybrid`)

```mermaid
flowchart LR
    U["URL String (128 tokens)"] --> CNN["Multi-Scale Char-CNN (k=3,5,7,9) → 256d"]
    T["21 Lexical + DNS Features"] --> MLP["Tabular MLP + LayerNorm → 64d"]
    CNN --> CAT["Concat (320d)"]
    MLP --> CAT
    CAT --> SAGE["Residual GraphSAGE (2-layer SAGEConv) → 2d Log-Priors"]
    SAGE --> BP["Differentiable Loopy BP Layer (5 iters, learned Ψ_r & α_r)"]
    BP --> TS["Temperature Scaling (T=1.038) → Calibrated Risk Score"]
```

### 3.1 Neural Priors & Graph Aggregation (`634,066` Trainable Parameters)
- **Multi-Scale Char-CNN:** `Embedding(97, 64)` followed by 4 parallel 1D convolutions (`kernel_size ∈ {3, 5, 7, 9}`, `64` filters each) with global max-pooling, projecting to `256` dimensions (`Dropout(0.3)`).
- **Tabular Stream:** `Linear(21, 64) → LayerNorm(64) → GELU → Dropout(0.25)`.
- **Residual GraphSAGE (`ResidualSAGEEncoder`):** Projects the `320`-dim fused vector to `128`-dim hidden space, applies 2 `SAGEConv` layers with `LayerNorm`, `GELU`, residual skip connections, and `Dropout(0.3)`, outputting 2-class node logits $\mathbf{z}_i \in \mathbb{R}^2$.
- **Log-Prior Extraction:**
  $$\log \phi_i(c) = \log \text{softmax}\!\left(\frac{\mathbf{z}_i}{\max(T, 0.1)}\right)_c, \quad c \in \{0, 1\}$$

### 3.2 Differentiable Loopy Belief Propagation Layer (`src/models/bp_layer.py`)
For each directed edge $(i \to j)$ of relation type $r$, the BP layer maintains log-messages $\log \mu_{i \to j}^{(t)}(x_j)$ initialized to $0$ and iterates $t = 1, \dots, K$ ($K = 5$) in the log-semiring:

1. **Incoming Message Aggregation:**
   $$m_i^{(t)}(x_i) = \log \phi_i(x_i) + \sum_{k \in \mathcal{N}(i)} \log \mu_{k \to i}^{(t-1)}(x_i)$$
2. **Cavity (Exclusion of Reverse Edge $j \to i$):**
   $$\log b_{i \setminus j}^{(t)}(x_i) = m_i^{(t)}(x_i) - \log \mu_{j \to i}^{(t-1)}(x_i)$$
3. **Log-Sum-Exp Message Update with Learnable Relation Potential $\Psi_r \in \mathbb{R}^{2 \times 2}$:**
   $$\log \tilde{\mu}_{i \to j}^{(t)}(x_j) = \text{LogSumExp}_{x_i \in \{0,1\}}\!\left(\log \Psi_r(x_i, x_j) + \log b_{i \setminus j}^{(t)}(x_i)\right)$$
   Normalized per edge via `log_softmax` over $x_j \in \{0, 1\}$.
4. **Learnable Per-Relation Damping ($\alpha_r = \sigma(\text{damping\_logit}_r)$):**
   $$\log \mu_{i \to j}^{(t)} = \alpha_r \cdot \log \tilde{\mu}_{i \to j}^{(t)} + (1 - \alpha_r) \cdot \log \mu_{i \to j}^{(t-1)}$$
5. **Final Node Belief:**
   $$\log b_i(x_i) = \text{LogSoftmax}\!\left(\log \phi_i(x_i) + \sum_{j \in \mathcal{N}(i)} \log \mu_{j \to i}^{(K)}(x_i)\right)$$

Because every operation (`LogSumExp`, `sigmoid`, `log_softmax`, `scatter_add`) is differentiable, gradients $\nabla_{\Psi_r} \mathcal{L}$ and $\nabla_{\alpha_r} \mathcal{L}$ flow directly through all $K=5$ BP iterations back into the GNN and Char-CNN.

---

## 4. In-Process Loss Functions, Optimization & Calibration

### 4.1 Smoothed Negative Log-Likelihood Loss
To prevent extreme logit saturation (`0.0000` / `1.0000` predictions), training minimizes **label-smoothed NLL** ($\epsilon = 0.08$) on the seed nodes $\mathcal{S}$ of each 2-hop ego-subgraph (`EgoSubgraphSampler`, fanout `(10, 5)`):

$$\mathcal{L}_{\text{smooth}} = (1 - \epsilon) \left(-\frac{1}{|\mathcal{S}|} \sum_{i \in \mathcal{S}} \log b_i(y_i)\right) + \epsilon \left(-\frac{1}{|\mathcal{S}|} \sum_{i \in \mathcal{S}} \frac{1}{2}\sum_{c=0}^{1} \log b_i(c)\right)$$

### 4.2 Optimization & Fault-Tolerant Training
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-3)` with `CosineAnnealingLR(eta_min=1e-5)` and gradient norm clipping (`max_norm = 1.5`).
- **Atomic Storepoints:** `scripts/train_industry.py` writes checkpoints atomically (`.pt.tmp` $\to$ `os.replace`) mid-epoch, at every epoch end, and on `KeyboardInterrupt`, enabling `--resume` without data loss.

### 4.3 Post-Hoc Temperature Scaling
After training, scalar temperature $T$ is fit on validation log-beliefs $\log \mathbf{b}_{\text{val}}$ via `L-BFGS` (`lr=0.05`, `50` iterations) to minimize validation NLL:

$$\min_{T \in [0.1, 10.0]} -\frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \log \text{softmax}\!\left(\frac{\log \mathbf{b}_i}{T}\right)_{y_i}$$

On the 120k PhiUSIIL validation split, this converged to **$T = 1.038$**.

---

## 5. Experimental Results & Findings

### 5.1 Large-Scale 120k GPU Training (`scripts/train_industry.py`)
Trained for `5` epochs (`326` batches/epoch, `batch_size=256`, `525.0s` total on RTX 2050 GPU):

| Metric | Value (20,712 Unseen-Domain Test URLs) |
|---|---|
| **ROC-AUC** | **0.9725** |
| **PR-AUC** | **0.9754** |
| **ECE (Expected Calibration Error)** | **0.0194** |
| **Calibrated Temperature $T$** | **1.038** |

**Learned Compatibility Potentials $\log \Psi_r$:**
- **Relation 0 (Same Domain):** $\begin{bmatrix} 1.459 & -1.214 \\ -1.033 & 1.467 \end{bmatrix}$
- **Relation 1 (Same TLD Bucket):** $\begin{bmatrix} 1.470 & -1.210 \\ -1.159 & 1.469 \end{bmatrix}$
- **Relation 2 (Same Path-Kit):** $\begin{bmatrix} 1.466 & -1.374 \\ -1.143 & 1.490 \end{bmatrix}$

All three relations learned strong positive diagonals (homophily: phishing connects to phishing, benign to benign) while retaining asymmetric off-diagonal weights.

![120k GPU Training Curves](../results/training_curves.png)

---

### 5.2 7-Method Multi-Relational DNS Benchmark (`experiments/run_benchmark.py`)
Evaluated over `3` random seeds (`50` epochs) on the heterogeneous DNS graph (`793` URLs, `570` domains, `783` IPs, `1,258` nameservers, `151` ASNs):

| Method | ROC-AUC | PR-AUC | TPR@0.1%FPR | ECE |
|---|---|---|---|---|
| **LightGBM (Feature-only)** | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.0000` |
| **H3 Hybrid (Learnable BP, Ours)** | **`0.9999 ± 0.0001`** | **`0.9999 ± 0.0002`** | **`0.9932 ± 0.0096`** | **`0.0050`** |
| **HeteroHGT** | `0.9994 ± 0.0008` | `0.9992 ± 0.0010` | `0.9893 ± 0.0084` | `0.0089` |
| **H2 Hybrid (Correct & Smooth)** | `0.9993 ± 0.0005` | `0.9990 ± 0.0007` | `0.9893 ± 0.0084` | `0.0643` |
| **GraphSAGE** | `0.9986 ± 0.0011` | `0.9982 ± 0.0014` | `0.9893 ± 0.0084` | `0.0052` |
| **H1 Hybrid (GNN + Post-hoc BP)** | `0.9985 ± 0.0011` | `0.9981 ± 0.0014` | `0.9893 ± 0.0084` | `0.0057` |
| **Loopy BP (Pure Graph)** | `0.9371 ± 0.0078` | `0.9253 ± 0.0028` | `0.8156 ± 0.0221` | `0.2139` |

---

### 5.3 Experiment A: Homophily, Label-Rate & Feature Regime Sweep (`experiments/exp_A_homophily.py`)
Key takeaway (`label_rate = 5%`, `feature_regime = full`, `2` seeds):

| Homophily Regime | LightGBM | LoopyBP | GraphSAGE | H1-Hybrid | **H3-PhishBP (Ours)** |
|---|---|---|---|---|---|
| **LOW ($h \approx 0.40$)** | `0.500 ± 0.000` | `0.671 ± 0.009` | `0.981 ± 0.003` | `0.957 ± 0.009` | **`0.997 ± 0.002`** |
| **MED ($h \approx 0.70$)** | `0.500 ± 0.000` | `0.740 ± 0.019` | `0.981 ± 0.003` | `0.975 ± 0.003` | **`0.997 ± 0.002`** |
| **HIGH ($h \approx 0.90$)** | `0.500 ± 0.000` | `0.792 ± 0.005` | `0.981 ± 0.003` | `0.976 ± 0.001` | **`0.993 ± 0.004`** |

When `feature_regime = none` (no node features, `lr = 5%`, `HIGH h≈0.90`), **H3-PhishBP reaches `0.9147 ± 0.0018`** vs. `0.7922` for LoopyBP and `0.5000` for GraphSAGE/LightGBM, confirming that H3 matches or exceeds the stronger paradigm in every regime.

![Experiment A ROC-AUC Heatmap](../results/exp_A_auc_heatmap.png)

---

### 5.4 Experiment B: Adversarial Robustness (`experiments/exp_B_robustness.py`)
Tested against **MimicIP** (spoofing `30%` of DNS A-records to co-locate with benign IPs), **URL-Padding** (lexical feature evasion), and **Combined** attacks:

| Perturbation Scenario | LightGBM | GraphSAGE | **H3 Hybrid (Ours)** |
|---|---|---|---|
| **Clean (No Attack)** | `1.0000` | `0.9991` | `0.9994` |
| **MimicIP (30% DNS A-records spoofed)** | `1.0000` | `0.9991` | `0.9987` |
| **URL-Padding (Feature evasion)** | `1.0000` | `1.0000` | `1.0000` |
| **Combined Attack (MimicIP + Padding)** | `1.0000` | `1.0000` | `1.0000` |

![Experiment B Adversarial Robustness Curve](../results/exp_B_robustness.png)

![Learned Relation Potentials Psi_r](../results/psi_heatmaps.png)

---

### 5.5 Live FastAPI Inference Verification (`src/server/app.py`)
After applying procedural benign augmentation and label smoothing, live `/predict` scores are well-calibrated and accurate on unseen real-world URLs:

| URL | Before Fix | After Fix | Verdict |
|---|---|---|---|
| `https://arxiv.org/abs/2301.00001` | `1.0000` (FP) | **`0.0252`** | `BENIGN` |
| `https://chatgpt.com/c/12345` | `1.0000` (FP) | **`0.0260`** | `BENIGN` |
| `https://codeforces.com/problemset` | `1.0000` (FP) | **`0.0257`** | `BENIGN` |
| `https://www.python.org` | `0.0037` | **`0.0311`** | `BENIGN` |
| `https://login-microsoft-online-verify.xyz/auth/session` | — | **`0.8709`** | `PHISHING` |
| `http://192.168.1.1/login.php` | `1.0000` | **`0.9649`** | `PHISHING` |
| `http://secure-paypal-login-verify.tk/account/update` | `1.0000` | **`0.9710`** | `PHISHING` |

---

## 6. Conclusion & Future Work

PhishBP demonstrates that combining **multi-scale character representations**, **domain-engineered lexical/DNS features**, **Residual GraphSAGE**, and a **differentiable Loopy Belief Propagation layer** yields a detector that is simultaneously **accurate** (`0.9725` ROC-AUC on 120k unseen-domain URLs, `0.9999` on the DNS benchmark), **well-calibrated** (`ECE = 0.0194`), **robust** under graph-structure attacks, and **practical** for real-time browser deployment.

**Future Extensions:**
1. Incorporate live **WHOIS age / TLS certificate issuer** features into the tabular stream.
2. Extend the graph to **page-level DOM & hyperlink graphs (RQ4)** for zero-day phishing kits hosted on compromised legitimate domains.
