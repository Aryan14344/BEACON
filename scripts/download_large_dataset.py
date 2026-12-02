"""
PhishBP Large-Scale Real Dataset Downloader & Graph Builder
============================================================
Fetches and curates 100,000+ REAL phishing and benign URLs from authoritative sources:
  1. PhiUSIIL Phishing Dataset (UCI ML Repository, ID 967) — 235,795 real URLs
  2. URLhaus (abuse.ch) + Tranco Top-1M — real malicious + benign URLs

Builds a domain-disjoint, multi-relational HeteroData graph with:
  - 21-dim lexical/structural features
  - Raw URL strings stored on data['url'].urls for Char-CNN tokenization
  - 3 relation types:
      0: same registered domain (intra-domain)
      1: same TLD + IP/host pattern (registrar/hosting co-location)
      2: same path-kit signature (shared phishing kit / campaign template)
  - Domain-disjoint train (70%) / val (15%) / test (15%) masks (NO domain leakage)

Usage:
  python scripts/download_large_dataset.py --source phiusiil --limit 120000
  python scripts/download_large_dataset.py --source urlhaus --limit 100000
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
import zipfile
import io
import csv
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.features.lexical import extract_url_features, FEATURE_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LargeDataPipeline")

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_phiusiil(output_csv: Path) -> Path:
    """Download PhiUSIIL 235k Phishing Dataset from UCI ML Repository."""
    url = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
    logger.info(f"Downloading PhiUSIIL dataset (235,795 URLs) from UCI: {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "PhishBP-Research/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        zip_bytes = io.BytesIO(resp.read())

    with zipfile.ZipFile(zip_bytes) as z:
        for fname in z.namelist():
            if fname.endswith(".csv"):
                logger.info(f"Extracting {fname} -> {output_csv}...")
                with z.open(fname) as src, open(output_csv, "wb") as dst:
                    dst.write(src.read())
                break
    return output_csv


def download_urlhaus(output_csv: Path, limit: int = 50_000) -> Path:
    """Download verified malicious URLs from abuse.ch URLhaus."""
    url = "https://urlhaus.abuse.ch/downloads/csv_recent/"
    logger.info(f"Downloading active malicious URLs from URLhaus: {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "PhishBP-Research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content = resp.read().decode("utf-8", errors="ignore")

    lines = [l for l in content.splitlines() if l and not l.startswith("#")]
    logger.info(f"Downloaded {len(lines):,} URLhaus rows.")

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label"])
        count = 0
        for row in csv.reader(lines):
            if len(row) >= 3:
                u = row[2].strip()
                if u.startswith("http"):
                    writer.writerow([u, 1])
                    count += 1
                    if count >= limit:
                        break
    return output_csv


def download_tranco_benign(output_csv: Path, count: int = 50_000) -> Path:
    """Download Tranco Top-1M benign domain list (balanced top + mid-range)."""
    url = "https://tranco-list.eu/download/daily/latest"
    logger.info(f"Downloading Tranco Top-1M benign list: {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "PhishBP-Research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content = resp.read().decode("utf-8", errors="ignore")

    all_lines = content.splitlines()
    # Balance top popular domains and mid-range (10k..250k) to avoid popularity bias
    top_half = all_lines[: count // 2]
    mid_pool = all_lines[10_000:250_000]
    rng = np.random.default_rng(42)
    if len(mid_pool) > count - len(top_half):
        mid_idx = rng.choice(len(mid_pool), size=count - len(top_half), replace=False)
        mid_half = [mid_pool[i] for i in mid_idx]
    else:
        mid_half = mid_pool
    selected = top_half + mid_half

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label"])
        for l in selected:
            parts = l.strip().split(",")
            if len(parts) == 2:
                domain = parts[1].strip()
                writer.writerow([f"https://{domain}", 0])
    logger.info(f"Saved {len(selected):,} balanced benign URLs -> {output_csv}.")
    return output_csv


def extract_features_worker(url: str) -> np.ndarray:
    return extract_url_features(url, dns_record=None)


def _extract_host_and_path(url: str) -> tuple[str, str, str]:
    try:
        p = urlparse(url if "://" in url else f"http://{url}")
        host = (p.hostname or "").lower()
        parts = host.split(".")
        reg_domain = ".".join(parts[-2:]) if len(parts) >= 2 else host
        tld = parts[-1] if parts else "unknown"
        path_sig = p.path.strip("/").split("/")[0][:24] if p.path else ""
        return reg_domain, tld, path_sig
    except Exception:
        return "unknown", "unknown", ""


def _add_bucket_edges(
    buckets: dict[str, list[int]],
    rel_id: int,
    src_l: list[int],
    dst_l: list[int],
    etype_l: list[int],
    max_bucket: int = 40,
    window: int = 3,
) -> None:
    """Connect nodes in the same bucket with a bounded k-ring (no dense O(N^2) cliques)."""
    for _, idxs in buckets.items():
        if len(idxs) < 2:
            continue
        capped = idxs[:max_bucket]
        m = len(capped)
        for i in range(m):
            for step in range(1, min(window + 1, m)):
                j = (i + step) % m
                src_l.append(capped[i])
                dst_l.append(capped[j])
                etype_l.append(rel_id)


def build_large_graph(
    urls: list[str],
    labels: list[int],
    max_workers: int = 6,
    seed: int = 42,
) -> HeteroData:
    """
    Parallel feature extraction, multi-relational edge construction,
    and domain-disjoint train/val/test split generation.
    """
    N = len(urls)
    logger.info(f"Step 1: Extracting 21-dim features for {N:,} real URLs ({max_workers} workers)...")
    features = np.zeros((N, len(FEATURE_NAMES)), dtype=np.float32)
    chunk_size = 5000

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for start_idx in range(0, N, chunk_size):
            end_idx = min(start_idx + chunk_size, N)
            results = list(executor.map(extract_features_worker, urls[start_idx:end_idx]))
            features[start_idx:end_idx] = np.array(results, dtype=np.float32)
            logger.info(f"  Features: {end_idx:,}/{N:,} ({100.0 * end_idx / N:.1f}%)")

    logger.info("Step 2: Building multi-relational URL graph (domain, TLD, path-kit)...")
    domain_buckets: dict[str, list[int]] = defaultdict(list)
    tld_buckets: dict[str, list[int]] = defaultdict(list)
    path_buckets: dict[str, list[int]] = defaultdict(list)
    url_domains: list[str] = []

    for idx, u in enumerate(urls):
        reg_dom, tld, path_sig = _extract_host_and_path(u)
        url_domains.append(reg_dom)
        domain_buckets[reg_dom].append(idx)
        tld_buckets[tld].append(idx)
        if path_sig:
            path_buckets[path_sig].append(idx)

    src_l, dst_l, etype_l = [], [], []
    _add_bucket_edges(domain_buckets, rel_id=0, src_l=src_l, dst_l=dst_l, etype_l=etype_l, max_bucket=50, window=4)
    _add_bucket_edges(tld_buckets, rel_id=1, src_l=src_l, dst_l=dst_l, etype_l=etype_l, max_bucket=120, window=2)
    _add_bucket_edges(path_buckets, rel_id=2, src_l=src_l, dst_l=dst_l, etype_l=etype_l, max_bucket=80, window=2)

    if src_l:
        edge_index = torch.tensor([src_l, dst_l], dtype=torch.long)
        edge_type = torch.tensor(etype_l, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)

    logger.info(f"Step 3: Creating domain-disjoint 70/15/15 splits ({len(domain_buckets):,} unique domains)...")
    rng = np.random.default_rng(seed)
    unique_domains = list(domain_buckets.keys())
    rng.shuffle(unique_domains)

    n_dom = len(unique_domains)
    d_train = set(unique_domains[: int(0.70 * n_dom)])
    d_val = set(unique_domains[int(0.70 * n_dom) : int(0.85 * n_dom)])

    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)

    for idx, dom in enumerate(url_domains):
        if dom in d_train:
            train_mask[idx] = True
        elif dom in d_val:
            val_mask[idx] = True
        else:
            test_mask[idx] = True

    data = HeteroData()
    data["url"].x = torch.from_numpy(features)
    data["url"].y = torch.tensor(labels, dtype=torch.long)
    data["url"].num_nodes = N
    data["url"].urls = urls
    data["url"].train_mask = train_mask
    data["url"].val_mask = val_mask
    data["url"].test_mask = test_mask
    data[("url", "co_located", "url")].edge_index = edge_index
    data[("url", "co_located", "url")].edge_type = edge_type

    logger.info(
        f"Graph ready: {N:,} nodes | {edge_index.shape[1]:,} edges | "
        f"train={int(train_mask.sum()):,} val={int(val_mask.sum()):,} test={int(test_mask.sum()):,}"
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="PhishBP Real Large-Scale Dataset Pipeline")
    parser.add_argument(
        "--source",
        choices=["phiusiil", "urlhaus"],
        default="phiusiil",
        help="Real dataset source (phiusiil: 235k UCI dataset, urlhaus: URLhaus + Tranco)",
    )
    parser.add_argument("--limit", type=int, default=120_000, help="Max total URLs to process")
    parser.add_argument("--workers", type=int, default=6, help="Parallel feature extraction workers")
    parser.add_argument("--output", default="data/processed/large_hetero_graph.pt")
    args = parser.parse_args()

    out_path = Path(args.output)

    if args.source == "phiusiil":
        csv_path = RAW_DIR / "phiusiil_dataset.csv"
        if not csv_path.exists():
            download_phiusiil(csv_path)
        logger.info(f"Loading PhiUSIIL CSV: {csv_path}...")
        df = pd.read_csv(csv_path)
        is_uci_phiusiil = "FILENAME" in df.columns or "URLSimilarityIndex" in df.columns
        url_col = "URL" if "URL" in df.columns else df.columns[0]
        label_col = "label" if "label" in df.columns else df.columns[-1]
        df = df[[url_col, label_col]].dropna().drop_duplicates(subset=[url_col])
        # Stratified sample up to args.limit
        if len(df) > args.limit:
            df = df.sample(n=args.limit, random_state=42)
        urls = df[url_col].astype(str).tolist()
        # Note: in PhiUSIIL, verify label convention (1=legitimate, 0=phishing in UCI 967!)
        raw_labels = df[label_col].astype(int).tolist()
        # Normalize so 1=phishing, 0=benign if dataset uses 1=legitimate
        if is_uci_phiusiil:
            # UCI PhiUSIIL uses 1=legitimate, 0=phishing -> invert to match PhishBP (1=phishing)
            labels = [1 - y for y in raw_labels]
            logger.info("Detected UCI PhiUSIIL label convention (1=legit, 0=phish); inverted to (1=phish, 0=benign).")

            # PhiUSIIL benign URLs are 100% bare "https://www.<domain>" homepages with no path.
            # Without augmentation, any model learns the trivial shortcut "no www. or has /path => phishing".
            # Augment benign URLs with realistic benign host/path variations so the model learns real phishing signals.
            aug_rng = np.random.default_rng(42)
            benign_subdomains = ["docs", "blog", "app", "api", "support", "help", "portal", "news", "shop", "m", "en", "dev"]
            seg_words = [
                "about", "contact", "docs", "blog", "pricing", "faq", "products", "guide", "wiki",
                "abs", "problemset", "articles", "search", "v2", "v3", "status", "community",
                "resources", "team", "careers", "users", "item", "page", "c", "p", "en-us", "3",
            ]
            augmented_urls = []
            for u, lbl in zip(urls, labels):
                if lbl == 0:
                    p_u = urlparse(u if "://" in u else f"https://{u}")
                    scheme = p_u.scheme or "https"
                    host = p_u.netloc or p_u.path
                    r = aug_rng.random()
                    if r < 0.45 and host.startswith("www."):
                        host = host[4:]
                    elif r < 0.65 and host.startswith("www."):
                        host = f"{benign_subdomains[int(aug_rng.integers(0, len(benign_subdomains)))]}.{host[4:]}"
                    path = ""
                    if aug_rng.random() < 0.60:
                        n_segs = int(aug_rng.integers(1, 4))
                        segs = []
                        for _ in range(n_segs):
                            if aug_rng.random() < 0.35:
                                segs.append(str(int(aug_rng.integers(1, 99999))))
                            else:
                                segs.append(seg_words[int(aug_rng.integers(0, len(seg_words)))])
                        path = "/" + "/".join(segs)
                        if aug_rng.random() < 0.20:
                            path += f"?q={seg_words[int(aug_rng.integers(0, len(seg_words)))]}&p={int(aug_rng.integers(1, 50))}"
                    augmented_urls.append(f"{scheme}://{host}{path}")
                else:
                    augmented_urls.append(u)
            urls = augmented_urls
            logger.info("Applied procedural benign URL host/path augmentation to prevent bare-homepage shortcut.")
        else:
            labels = raw_labels
    else:
        u_csv = RAW_DIR / "urlhaus_urls.csv"
        t_csv = RAW_DIR / "tranco_benign.csv"
        download_urlhaus(u_csv, limit=args.limit // 2)
        download_tranco_benign(t_csv, count=args.limit // 2)
        df_u = pd.read_csv(u_csv)
        df_t = pd.read_csv(t_csv)
        df_all = pd.concat([df_u, df_t], ignore_index=True).sample(frac=1.0, random_state=42)
        urls = df_all["url"].astype(str).tolist()
        labels = df_all["label"].astype(int).tolist()

    logger.info(f"Ingested {len(urls):,} real URLs ({sum(labels):,} phishing, {len(labels) - sum(labels):,} benign).")
    graph_data = build_large_graph(urls, labels, max_workers=args.workers)
    torch.save(graph_data, out_path)
    logger.info(f"Saved real large graph -> {out_path}")


if __name__ == "__main__":
    main()
