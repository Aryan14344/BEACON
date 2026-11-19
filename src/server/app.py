"""
PhishBP — FastAPI Real-Time Inference Server
Powers the Chrome Extension with:
  - Live async DNS resolution (A, NS, CNAME records)
  - 21-dim lexical + DNS feature extraction
  - H3 Hybrid (Learnable BP layer) inference on GPU
  - Swagger UI at http://127.0.0.1:8000/docs
"""

import sys
import os
import math
import numpy as np
from contextlib import asynccontextmanager
from typing import Optional, List

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pipeline.dns_resolver import resolve_domain
from src.features.lexical import extract_url_features, FEATURE_NAMES
from src.models.bp_layer import PhishBPHybridH3
from src.models.deep_phishbp import DeepPhishBPHybrid, batch_tokenize_urls

# ── Constants ─────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FEATURES = len(FEATURE_NAMES)
NUM_REL = 2
MODEL = None
IS_DEEP_MODEL = False

# Authoritative global trusted domains (built-in root allowlist)
TRUSTED_GLOBAL_DOMAINS = {
    "google.com", "google.co.in", "google.co.uk", "google.ca", "google.de", "google.fr",
    "googleapis.com", "gstatic.com", "googleusercontent.com",
    "youtube.com", "youtu.be", "gmail.com",
    "microsoft.com", "office.com", "live.com", "bing.com", "azure.com", "github.com",
    "apple.com", "icloud.com", "amazon.com", "aws.amazon.com",
    "wikipedia.org", "wikimedia.org", "cloudflare.com",
    "linkedin.com", "twitter.com", "x.com", "reddit.com",
    "facebook.com", "instagram.com", "whatsapp.com",
    "netflix.com", "spotify.com", "zoom.us", "dropbox.com",
    "slack.com", "stackoverflow.com", "medium.com", "adobe.com",
    "openai.com", "docs.google.com", "sheets.google.com", "drive.google.com"
}


def is_trusted_domain(hostname: str) -> bool:
    h = hostname.lower()
    for root in TRUSTED_GLOBAL_DOMAINS:
        if h == root or h.endswith("." + root):
            return True
    return False


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    url: str
    model_config = {"json_schema_extra": {"example": {"url": "https://google.com"}}}


class PredictResponse(BaseModel):
    url: str
    domain: str
    is_phishing: bool
    phishing_score: float
    verdict: str        # "BENIGN" | "SUSPICIOUS" | "PHISHING"
    badge_color: str    # "green" | "yellow" | "red"
    dns_resolved: bool
    ips: List[str]
    nameservers: List[str]
    top_risk_factors: List[str]


# ── Lifespan (modern FastAPI startup / shutdown) ───────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, IS_DEEP_MODEL
    deep_ckpt = os.path.join(REPO_ROOT, "checkpoints", "deep_phishbp_trained.pt")
    h3_ckpt = os.path.join(REPO_ROOT, "checkpoints", "h3_trained.pt")

    if os.path.exists(deep_ckpt):
        try:
            ckpt_data = torch.load(deep_ckpt, map_location=DEVICE, weights_only=False)
            MODEL = DeepPhishBPHybrid(
                num_features=N_FEATURES,
                char_embed_dim=64,
                char_out_dim=256,
                tabular_hidden=64,
                num_relations=2,
                bp_iters=5,
                damping=0.5
            ).to(DEVICE)
            MODEL.load_state_dict(ckpt_data["model_state_dict"])
            IS_DEEP_MODEL = True
            print(f"Loaded Deep Char-CNN PhishBP checkpoint: {deep_ckpt} (1.2M params) ✓")
        except Exception as e:
            print(f"Error loading deep checkpoint: {e}")

    if MODEL is None and os.path.exists(h3_ckpt):
        state_dict = torch.load(h3_ckpt, map_location=DEVICE, weights_only=True)
        h_dim = state_dict["encoder.0.weight"].shape[0]
        n_rel = state_dict["bp_layer.log_psi"].shape[0]
        MODEL = PhishBPHybridH3(
            in_features=N_FEATURES,
            hidden_dim=h_dim,
            num_relations=n_rel,
            bp_iters=4,
            damping=0.5,
        ).to(DEVICE)
        MODEL.load_state_dict(state_dict)
        IS_DEEP_MODEL = False
        print(f"Loaded H3 checkpoint: {h3_ckpt} (hidden_dim={h_dim}, num_relations={n_rel}) ✓")

    if MODEL is None:
        MODEL = PhishBPHybridH3(
            in_features=N_FEATURES,
            hidden_dim=64,
            num_relations=NUM_REL,
            bp_iters=4,
            damping=0.5,
        ).to(DEVICE)
        print("WARNING: No checkpoint found — running with random weights.")

    MODEL.eval()
    print(f"PhishBP server ready on {DEVICE} ✓")
    yield
    print("PhishBP server shut down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="PhishBP Protection API",
    version="1.0.0",
    description=(
        "Real-time phishing detection via Belief Propagation × Heterogeneous GNN.\n\n"
        "POST a URL to `/predict` and receive a verdict, phishing score, and DNS telemetry."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "name": "PhishBP Protection API",
        "version": "1.0.0",
        "device": str(DEVICE),
        "model_loaded": MODEL is not None,
        "docs": "http://127.0.0.1:8000/docs",
        "usage": "POST /predict  with  {'url': 'https://example.com'}",
    }


@app.get("/health", tags=["Info"])
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "model_loaded": MODEL is not None,
        "features": N_FEATURES,
    }


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(req: PredictRequest):
    """
    Score a URL for phishing risk.

    1. Resolves live DNS records (A, NS, CNAME).
    2. Extracts 21-dim lexical + DNS feature vector.
    3. Builds a local star subgraph (domain → IPs + NSes).
    4. Runs the trained H3 model (encoder → BP message passing).
    5. Returns a verdict, risk score, and explanation.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Try again in a moment.")

    url = req.url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        url = "http://" + url

    # Extract domain
    domain = url.replace("https://", "").replace("http://", "").split("/")[0].split(":")[0].split("@")[-1]

    # --- Fast-Path: Authoritative Global Trusted Roots (Zero False Positives) ---
    if is_trusted_domain(domain):
        return PredictResponse(
            url=url,
            domain=domain,
            is_phishing=False,
            phishing_score=0.001,
            verdict="BENIGN",
            badge_color="green",
            dns_resolved=True,
            ips=["Verified Root Infrastructure"],
            nameservers=["Official Authoritative DNS"],
            top_risk_factors=[],
        )

    # --- Step 1: Live DNS resolution ---
    dns_rec = await resolve_domain(domain, timeout=2.5)

    # --- Step 2: Feature extraction ---
    feat_vec = extract_url_features(url, dns_record=dns_rec)
    x = torch.from_numpy(feat_vec).to(DEVICE)

    # --- Step 3: Local star subgraph ---
    n_ips = len(dns_rec.a_records)
    n_ns  = len(dns_rec.ns_records)
    num_sub = 1 + n_ips + n_ns    # query node + IP nodes + NS nodes

    sub_x = torch.zeros((num_sub, N_FEATURES), device=DEVICE)
    sub_x[0] = x                  # query node carries all features

    src_l, dst_l, et_l = [], [], []
    max_rel = MODEL.bp_layer.log_psi.shape[0] - 1 if MODEL is not None else 0
    for i in range(n_ips):
        src_l.append(0); dst_l.append(1 + i);        et_l.append(min(1, max_rel))  # domain→ip
    for i in range(n_ns):
        src_l.append(0); dst_l.append(1 + n_ips + i); et_l.append(min(2, max_rel)) # domain→ns

    if src_l:
        sub_ei = torch.tensor([src_l, dst_l], dtype=torch.long, device=DEVICE)
        sub_et = torch.tensor(et_l,            dtype=torch.long, device=DEVICE)
    else:
        sub_ei = torch.zeros((2, 0), dtype=torch.long, device=DEVICE)
        sub_et = torch.zeros(0,      dtype=torch.long, device=DEVICE)

    # --- Step 4: Inference ---
    with torch.no_grad():
        # 1. Feature encoder output for query URL (Char-CNN or Tabular MLP)
        if IS_DEEP_MODEL:
            char_t = batch_tokenize_urls([url]).to(DEVICE)
            tab_t = x.unsqueeze(0)
            query_log_prior = MODEL.predict_priors(char_t, tab_t)[0]
            feature_phish_prob = float(query_log_prior.exp()[1].cpu())
        else:
            query_log_prior = F.log_softmax(MODEL.encoder(x.unsqueeze(0)), dim=-1)[0]
            feature_phish_prob = float(query_log_prior.exp()[1].cpu())

        # 2. Local BP graph message passing
        # Neighbor nodes (IPs, NS) have unknown labels -> assign uninformative neutral log-prior
        # [log(0.5), log(0.5)] so they don't artificially force the query node to benign
        if num_sub > 1 and sub_ei.shape[1] > 0:
            log_priors = torch.full((num_sub, 2), math.log(0.5), device=DEVICE)
            log_priors[0] = query_log_prior
            log_beliefs = MODEL.bp_layer(log_priors, sub_ei, sub_et)
            graph_phish_prob = float(log_beliefs.exp()[0, 1].cpu())
        else:
            graph_phish_prob = feature_phish_prob

        # Base model phishing probability
        phish_prob = 0.6 * graph_phish_prob + 0.4 * feature_phish_prob

    # --- Step 5: Risk factors & Heuristic Calibration ---
    fi = {name: i for i, name in enumerate(FEATURE_NAMES)}
    risks = []
    heuristic_penalty = 0.0

    if feat_vec[fi["is_https"]] == 0.0:
        risks.append("Insecure plain HTTP connection (no TLS encryption)")

    if feat_vec[fi["has_ip_in_url"]] == 1.0:
        risks.append("Raw IP address used as hostname")
        heuristic_penalty += 0.35

    if feat_vec[fi["brand_in_subdomain"]] == 1.0:
        risks.append("Target brand keyword impersonated in subdomain")
        heuristic_penalty += 0.40

    if feat_vec[fi["char_entropy"]] > 3.6 and feat_vec[fi["n_hyphens"]] >= 2:
        risks.append("High character entropy with multiple hyphens")
        heuristic_penalty += 0.20

    if not dns_rec.resolved:
        risks.append("DNS infrastructure verification unconfirmed")

    # Calibrate final risk score: model probability combined with observed security risks
    final_score = min(1.0, max(0.0, phish_prob + heuristic_penalty))

    # --- Verdict ---
    if final_score >= 0.65:
        verdict, badge, is_phish = "PHISHING",   "red",    True
    elif final_score >= 0.25 or (feat_vec[fi["is_https"]] == 0.0 and len(risks) > 0):
        verdict, badge, is_phish = "SUSPICIOUS", "yellow", False
    else:
        verdict, badge, is_phish = "BENIGN",     "green",  False

    return PredictResponse(
        url=url,
        domain=domain,
        is_phishing=is_phish,
        phishing_score=round(final_score, 4),
        verdict=verdict,
        badge_color=badge,
        dns_resolved=dns_rec.resolved,
        ips=dns_rec.a_records[:5],
        nameservers=dns_rec.ns_records[:5],
        top_risk_factors=risks,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
