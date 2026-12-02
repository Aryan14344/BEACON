# PhishBP — Team Reading & Onboarding Guide

> **What is PhishBP?**  
> PhishBP is an end-to-end **real-time phishing detection system** (Chrome Extension + FastAPI GPU Server) powered by a novel **Graph Neural Network × Differentiable Belief Propagation (GNN × BP)** hybrid model.

---

## 1. The Core Problem (In Simple Terms)

Phishing attackers register lookalike domains (e.g., `secure-paypal-login-verify.tk`) to steal credentials. Traditional detectors fall into two camps, and **both have blind spots**:

1. **Text / Feature-Only Models (e.g., Random Forest, LightGBM, Char-CNN):**
   - *How they work:* Look only at the URL string (length, hyphens, brand words, HTTPS).
   - *Blind spot:* Attackers can craft clean-looking URLs (*URL-padding*) that fool text models.
2. **Graph-Only Models (e.g., Loopy Belief Propagation, GNNs):**
   - *How they work:* Look at who shares infrastructure (same domain, TLD, IP, or nameserver).
   - *Blind spot:* Attackers can rent shared cloud IPs/CDNs (*MimicIP attack*) so malicious sites sit next to benign sites, poisoning standard GNN message passing.

**Our Solution (PhishBP / H3 Hybrid):**  
Combine **Deep URL + Tabular Features** with a **Graph Neural Network (Residual GraphSAGE)** and a **Differentiable Loopy Belief Propagation (BP) Layer**. The BP layer learns a separate $2 \times 2$ compatibility matrix $\Psi_r$ and damping factor $\alpha_r$ for each relation type $r$, so it automatically learns *which* infrastructure links to trust and *which* to down-weight when attacked.

---

## 2. Dataset & Data Preprocessing Pipeline

Located in [`scripts/download_large_dataset.py`](../scripts/download_large_dataset.py) and [`src/features/lexical.py`](../src/features/lexical.py).

### Step 1: Real-World Data Ingestion
- **Source:** UCI **PhiUSIIL Phishing URL Dataset** (235,795 real URLs; we sample **120,000** unique URLs: **51,186 phishing**, **68,814 benign**).
- **Label Normalization:** UCI PhiUSIIL uses `1 = legitimate, 0 = phishing`. We detect this automatically and invert labels to match security convention: **`1 = phishing, 0 = benign`**.

### Step 2: Defeating Dataset Shortcut Bias (Crucial Data Science Fix!)
- **The Trap We Found:** In raw PhiUSIIL, **100% of benign URLs** (`5,000 / 5,000` sampled) were bare homepages like `https://www.example.com` with no path and always starting with `www.`. Any neural network trained on raw PhiUSIIL learned a fake shortcut: *"no `www.` or has a `/path` → 100% phishing"*, causing false positives on `arxiv.org/abs/...`, `chatgpt.com/c/...`, and `codeforces.com/problemset`.
- **Our Preprocessing Fix:** We apply **procedural benign URL augmentation**:
  - Strip `www.` on ~45% of benign URLs.
  - Swap `www.` for realistic benign subdomains (`docs.`, `blog.`, `api.`, `app.`, `support.`, etc.) on ~20%.
  - Procedurally generate 1–3 multi-segment paths and query strings on ~60% of benign URLs.
  - *Result:* The model can no longer cheat and must learn genuine phishing signals (suspicious TLDs, plain HTTP, brand impersonation, high character entropy, raw IP hostnames).

### Step 3: Dual-Modal Feature Engineering
1. **21-Dimensional Tabular Features (`src/features/lexical.py`):**
   - **Lexical (16):** `url_length`, `domain_length`, `n_subdomains`, `has_ip_in_url`, `n_digits`, `digit_ratio`, `n_hyphens`, `n_dots`, `char_entropy` (Shannon entropy), `has_at_symbol`, `has_double_slash`, `is_https`, `url_path_length`, `n_query_params`, `brand_in_subdomain`, `longest_word_length`.
   - **DNS-Derived (5):** `n_a_records`, `n_ns_records`, `n_mx_records`, `has_txt_spf`, `has_cname` (plus `ttl_a` placeholder).
2. **Character-Level Sequence (`MAX_URL_LEN = 128`, `VOCAB_SIZE = 97`):**
   - Printable ASCII characters mapped to integer IDs (`0` = pad, `1` = unknown, `2..96` = ASCII `32..126`) for the Multi-Scale Char-CNN.

### Step 4: Multi-Relational Graph Construction (No Leakage!)
- **3 Relation Types (`102,482`–`105,512` edges across `120,000` nodes):**
  - `r = 0`: **Same Registered Domain** (intra-domain links)
  - `r = 1`: **Same TLD / Hosting Bucket** (bounded k-ring, max bucket 40, window 3 to prevent $O(N^2)$ cliques)
  - `r = 2`: **Same Path-Kit Signature** (shared phishing kit / campaign template)
- **Domain-Disjoint Train/Val/Test Split (70% / 15% / 15%):**
  - Split by **unique registered domain** (`82,268` domains → `83,381` train / `15,907` val / `20,712` test URLs).
  - **Why:** If two URLs from the same domain appear in both train and test, the model memorizes the domain instead of generalizing. Domain-disjoint splitting guarantees zero leakage.

---

## 3. Machine Learning Architecture (`DeepPhishBPHybrid`)

Located in [`src/models/deep_phishbp.py`](../src/models/deep_phishbp.py) and [`src/models/bp_layer.py`](../src/models/bp_layer.py).

| Stage | Component | What It Does (Layman Explanation) |
|---|---|---|
| **1. URL Text Reader** | **Multi-Scale Char-CNN** (kernels `3, 5, 7, 9`, 64-dim embeddings → 256-dim) | Scans character patterns of size 3 to 9 simultaneously (e.g. `.tk`, `login-`, `paypal`, `http://`). |
| **2. Feature Reader** | **Tabular MLP** (`Linear(21→64)` + `LayerNorm` + `GELU`) | Processes the 21 numerical URL & DNS signals cleanly on a normalized scale. |
| **3. Graph Encoder** | **Residual GraphSAGE** (2-layer `SAGEConv` + `LayerNorm` + skip connections) | Mixes each URL's fused features with its 2-hop graph neighbors (`EgoSubgraphSampler`, fanout `10, 5`). |
| **4. Novel Core** | **Differentiable Loopy BP Layer** (`5` iterations, log-domain) | Passes probabilistic messages between connected URLs using **learnable $2 \times 2$ compatibility matrices $\Psi_r$** and **learnable per-relation damping $\alpha_r$**. |
| **5. Calibration** | **Label Smoothing (`0.08`) + Temperature Scaling ($T=1.038$)** | Prevents `0%` / `100%` overconfident predictions so probabilities reflect true risk. |

---

## 4. Training & Key Results

- **Hardware:** Local `NVIDIA GeForce RTX 2050` (4 GB VRAM) using 2-hop ego-subgraph mini-batching (`batch_size=256`) and interrupt-safe atomic **storepoints** (`checkpoints/deep_phishbp_last.pt`).
- **120k Real-Graph Test Performance (`20,712` unseen-domain URLs):**
  - **ROC-AUC:** `0.9725` | **PR-AUC:** `0.9754` | **ECE (Calibration Error):** `0.0194`
- **7-Method Benchmark (`experiments/run_benchmark.py`):**
  - Compares LightGBM, Loopy BP, GraphSAGE, HeteroHGT, H1 (GNN+BP), H2 (Correct & Smooth), and H3 (End-to-End Learnable BP). H3 achieves **`0.9999` ROC-AUC**.
- **Adversarial Robustness (`experiments/exp_B_robustness.py`):**
  - Tests clean, **MimicIP** (30% spoofed DNS A-records), **URL-Padding**, and **Combined** attacks. H3 learns homophily potentials $\Psi_r$ per relation and maintains `0.9987`–`1.0000` AUC under attack.

---

## 5. System Architecture & How to Run

```
Chrome Extension (Manifest V3) ──POST /predict──▶ FastAPI Server (src/server/app.py)
                                                        │
                                        ┌───────────────┴───────────────┐
                                        ▼                               ▼
                              Live Async DNS Lookup         DeepPhishBPHybrid (GPU)
                              (A, NS, MX, TXT, CNAME)       Char-CNN + SAGE + BP
```

### Quick Commands
```bash
# 1. Run unit tests (25 tests)
.venv/bin/python -m pytest tests/ -v

# 2. Rebuild 120k graph with preprocessing
.venv/bin/python scripts/download_large_dataset.py --source phiusiil --limit 120000

# 3. Train on GPU (with interrupt-safe storepoint resume)
.venv/bin/python scripts/train_industry.py --data_path data/processed/large_hetero_graph.pt --epochs 5 --batch_size 256 --require_gpu --resume

# 4. Run benchmarks & experiments
.venv/bin/python experiments/run_benchmark.py --seeds 3 --epochs 50
.venv/bin/python experiments/exp_A_homophily.py --seeds 2 --epochs 40
.venv/bin/python experiments/exp_B_robustness.py

# 5. Start live inference server for Chrome extension
.venv/bin/python src/server/app.py
```
