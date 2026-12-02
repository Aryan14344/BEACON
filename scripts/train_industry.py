"""
PhishBP Production Research Training Engine (Real Subgraph Mini-Batching)
=========================================================================
Trains the Dual-Stream DeepPhishBPHybrid:
  - Multi-Scale Char-CNN (kernels 3, 5, 7, 9) over real URL strings
  - Dense Tabular DNS/Lexical Stream
  - Residual GraphSAGE Encoder over real 2-hop ego-subgraphs
  - Differentiable Loopy Belief Propagation Layer (learned Ψ_r & damping α_r)
  - Post-training Temperature Scaling on Validation Set for calibrated ECE

Usage:
  python scripts/train_industry.py --data_path data/processed/large_hetero_graph.pt --epochs 25 --batch_size 256
"""

from __future__ import annotations

import os
import sys
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

from src.models.deep_phishbp import DeepPhishBPHybrid, batch_tokenize_urls, MAX_URL_LEN, VOCAB_SIZE
from src.features.lexical import FEATURE_NAMES
from src.eval.metrics import evaluate

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DeepPhishBP-Train")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_real_graph(data_path: str):
    """Load real HeteroData graph and extract unified node/edge/split tensors."""
    path = Path(data_path)
    if not path.exists():
        fallback = Path("data/processed/hetero_graph.pt")
        if fallback.exists():
            logger.warning(f"{path} not found. Falling back to {fallback}.")
            path = fallback
        else:
            logger.error(f"No graph found at {path}. Run scripts/download_large_dataset.py first.")
            sys.exit(1)

    logger.info(f"Loading graph: {path} ({path.stat().st_size / 1e6:.2f} MB)")
    data = torch.load(path, weights_only=False)

    if ("url", "co_located", "url") in data.edge_types:
        x_tab = data["url"].x.float()
        y = data["url"].y.long()
        edge_index = data[("url", "co_located", "url")].edge_index.long()
        edge_type = data[("url", "co_located", "url")].edge_type.long()
        num_rel = int(edge_type.max().item()) + 1 if edge_type.numel() > 0 else 3
        urls = list(getattr(data["url"], "urls", [f"https://node-{i}.invalid" for i in range(x_tab.size(0))]))
        N = x_tab.size(0)
        url_count = N

        if hasattr(data["url"], "train_mask"):
            train_idx = data["url"].train_mask.nonzero(as_tuple=True)[0].numpy()
            val_idx = data["url"].val_mask.nonzero(as_tuple=True)[0].numpy()
            test_idx = data["url"].test_mask.nonzero(as_tuple=True)[0].numpy()
        else:
            rng = np.random.default_rng(42)
            perm = rng.permutation(N)
            train_idx = perm[: int(0.70 * N)]
            val_idx = perm[int(0.70 * N) : int(0.85 * N)]
            test_idx = perm[int(0.85 * N) :]
    else:
        # Multi-node-type HeteroData (url, domain, ip, nameserver)
        node_types = ["url", "domain", "ip", "nameserver"]
        offsets = {}
        total_nodes = 0
        for nt in node_types:
            offsets[nt] = total_nodes
            total_nodes += data[nt].num_nodes if nt in data.node_types else 0

        all_src, all_dst, all_etype = [], [], []
        rel_map = {
            ("url", "resolves_to", "domain"): 0,
            ("domain", "resolves_to", "ip"): 1,
            ("domain", "uses_ns", "nameserver"): 2,
        }
        for etype, rel_id in rel_map.items():
            if etype in data.edge_types:
                ei = data[etype].edge_index
                src_t, _, dst_t = etype
                all_src.append(ei[0] + offsets[src_t])
                all_dst.append(ei[1] + offsets[dst_t])
                all_etype.append(torch.full((ei.shape[1],), rel_id, dtype=torch.long))

        edge_index = torch.stack([torch.cat(all_src), torch.cat(all_dst)], dim=0) if all_src else torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.cat(all_etype) if all_etype else torch.zeros(0, dtype=torch.long)
        num_rel = 3

        in_dim = data["url"].x.shape[1]
        x_tab = torch.zeros((total_nodes, in_dim), dtype=torch.float32)
        x_tab[offsets["url"] : offsets["url"] + data["url"].num_nodes] = data["url"].x.float()

        y = torch.full((total_nodes,), -1, dtype=torch.long)
        for nt in node_types:
            if nt in data.node_types and hasattr(data[nt], "y"):
                y[offsets[nt] : offsets[nt] + data[nt].num_nodes] = data[nt].y.long()

        url_names = list(getattr(data["url"], "names", [f"https://node-{i}.invalid" for i in range(data["url"].num_nodes)]))
        urls = url_names + [f"https://infra-{i}.internal" for i in range(total_nodes - len(url_names))]

        url_count = data["url"].num_nodes
        rng = np.random.default_rng(42)
        perm = rng.permutation(url_count) + offsets["url"]
        train_idx = perm[: int(0.70 * url_count)]
        val_idx = perm[int(0.70 * url_count) : int(0.85 * url_count)]
        test_idx = perm[int(0.85 * url_count) :]

    return x_tab, y, edge_index, edge_type, num_rel, urls, train_idx, val_idx, test_idx, url_count


class EgoSubgraphSampler:
    """
    Fast, dependency-free 2-hop ego-subgraph sampler over real graph edges.
    Avoids any fake chain edges and works without torch-sparse / pyg-lib.
    """

    def __init__(self, num_nodes: int, edge_index: torch.Tensor, edge_type: torch.Tensor, fanout: tuple[int, int] = (10, 5)):
        self.num_nodes = num_nodes
        self.fanout = fanout
        self.adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]

        src_np = edge_index[0].numpy()
        dst_np = edge_index[1].numpy()
        et_np = edge_type.numpy()
        for s, d, r in zip(src_np, dst_np, et_np):
            self.adj[int(s)].append((int(d), int(r)))
            self.adj[int(d)].append((int(s), int(r)))

    def sample_batch(self, seed_nodes: np.ndarray, rng: np.random.Generator):
        """Return (sub_nodes, sub_edge_index, sub_edge_type, num_seeds)."""
        node_to_local: dict[int, int] = {}
        ordered_nodes: list[int] = []

        for s in seed_nodes:
            s_int = int(s)
            if s_int not in node_to_local:
                node_to_local[s_int] = len(ordered_nodes)
                ordered_nodes.append(s_int)
        num_seeds = len(ordered_nodes)

        frontier = list(ordered_nodes)
        edges_seen: set[tuple[int, int, int]] = set()
        sub_src, sub_dst, sub_et = [], [], []

        for k in self.fanout:
            next_frontier = []
            for u in frontier:
                nbrs = self.adj[u]
                if not nbrs:
                    continue
                if len(nbrs) > k:
                    chosen_idx = rng.choice(len(nbrs), size=k, replace=False)
                    chosen = [nbrs[i] for i in chosen_idx]
                else:
                    chosen = nbrs

                u_loc = node_to_local[u]
                for v, r in chosen:
                    if v not in node_to_local:
                        node_to_local[v] = len(ordered_nodes)
                        ordered_nodes.append(v)
                        next_frontier.append(v)
                    v_loc = node_to_local[v]
                    a, b = (u_loc, v_loc) if u_loc <= v_loc else (v_loc, u_loc)
                    if (a, b, r) not in edges_seen:
                        edges_seen.add((a, b, r))
                        sub_src.append(a)
                        sub_dst.append(b)
                        sub_et.append(r)
            frontier = next_frontier

        sub_nodes = torch.tensor(ordered_nodes, dtype=torch.long)
        if sub_src:
            sub_ei = torch.tensor([sub_src, sub_dst], dtype=torch.long)
            sub_et_t = torch.tensor(sub_et, dtype=torch.long)
        else:
            sub_ei = torch.zeros((2, 0), dtype=torch.long)
            sub_et_t = torch.zeros(0, dtype=torch.long)

        return sub_nodes, sub_ei, sub_et_t, num_seeds


@torch.no_grad()
def evaluate_split(
    model: DeepPhishBPHybrid,
    sampler: EgoSubgraphSampler,
    split_idx: np.ndarray,
    x_char_all: torch.Tensor,
    x_tab_all: torch.Tensor,
    y_all: torch.Tensor,
    batch_size: int,
    seed: int = 0,
):
    model.eval()
    rng = np.random.default_rng(seed)
    preds, targets, logits_list = [], [], []

    for start in range(0, len(split_idx), batch_size):
        batch_seeds = split_idx[start : start + batch_size]
        sub_nodes, sub_ei, sub_et, n_seeds = sampler.sample_batch(batch_seeds, rng)

        bx_char = x_char_all[sub_nodes].to(DEVICE)
        bx_tab = x_tab_all[sub_nodes].to(DEVICE)
        sub_ei_d = sub_ei.to(DEVICE)
        sub_et_d = sub_et.to(DEVICE)

        log_beliefs = model(bx_char, bx_tab, sub_ei_d, sub_et_d)
        seed_log_beliefs = log_beliefs[:n_seeds]
        probs = seed_log_beliefs.exp()[:, 1].cpu().numpy()

        preds.append(probs)
        logits_list.append(seed_log_beliefs.cpu())
        targets.append(y_all[sub_nodes[:n_seeds]].numpy())

    y_score = np.concatenate(preds)
    y_true = np.concatenate(targets)
    all_log_beliefs = torch.cat(logits_list, dim=0)
    res = evaluate(y_true=y_true, y_score=y_score, method="DeepPhishBP")
    return res, all_log_beliefs, torch.from_numpy(y_true).long()


def fit_temperature_scaling(model: DeepPhishBPHybrid, val_log_beliefs: torch.Tensor, val_y: torch.Tensor) -> float:
    """Optimize scalar temperature T on validation log-beliefs to minimize NLL / ECE."""
    temp = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([temp], lr=0.05, max_iter=50)
    logits = val_log_beliefs.detach()

    def closure():
        opt.zero_grad()
        scaled = F.log_softmax(logits / temp.clamp(min=0.1, max=10.0), dim=-1)
        loss = F.nll_loss(scaled, val_y)
        loss.backward()
        return loss

    opt.step(closure)
    best_t = float(temp.clamp(min=0.1, max=10.0).item())
    with torch.no_grad():
        model.temperature.fill_(best_t)
    return best_t


def _atomic_save(payload: dict, path: Path) -> None:
    """Write checkpoint atomically so an interruption mid-write never corrupts it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Subgraph Mini-Batch Training for DeepPhishBP")
    parser.add_argument("--data_path", default="data/processed/large_hetero_graph.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bp_iters", type=int, default=5)
    parser.add_argument("--output_path", default="checkpoints/deep_phishbp_trained.pt")
    parser.add_argument("--storepoint_path", default="checkpoints/deep_phishbp_last.pt")
    parser.add_argument("--resume", action="store_true", help="Resume training from --storepoint_path if it exists")
    parser.add_argument("--require_gpu", action="store_true", help="Abort if CUDA GPU is not available")
    args = parser.parse_args()

    if args.require_gpu and not torch.cuda.is_available():
        logger.error("CUDA GPU required (--require_gpu) but torch.cuda.is_available() is False.")
        sys.exit(1)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"Using CUDA GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    else:
        logger.warning("CUDA not available — running on CPU.")

    x_tab, y, edge_index, edge_type, num_rel, urls, train_idx, val_idx, test_idx, url_count = load_real_graph(args.data_path)

    logger.info("Tokenizing real URL strings for Char-CNN...")
    x_char = batch_tokenize_urls(urls, max_len=MAX_URL_LEN)
    if torch.cuda.is_available():
        x_char = x_char.pin_memory()
        x_tab = x_tab.pin_memory()

    sampler = EgoSubgraphSampler(
        num_nodes=x_tab.size(0),
        edge_index=edge_index,
        edge_type=edge_type,
        fanout=(10, 5),
    )

    model = DeepPhishBPHybrid(
        num_features=x_tab.shape[1],
        char_embed_dim=64,
        char_out_dim=256,
        tabular_hidden=64,
        num_relations=num_rel,
        bp_iters=args.bp_iters,
        damping=0.5,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_batches = max(1, (len(train_idx) + args.batch_size - 1) // args.batch_size)

    logger.info("=" * 78)
    logger.info("PHISHBP REAL-GRAPH SUBGRAPH TRAINING")
    logger.info("=" * 78)
    logger.info(f"Device:             {DEVICE}")
    logger.info(f"Parameters:         {total_params:,} (Char-CNN + Tabular + ResidualSAGE + BP)")
    logger.info(f"Graph:              {x_tab.size(0):,} nodes | {edge_index.size(1):,} edges | {num_rel} relations")
    logger.info(f"Splits (disjoint):  train={len(train_idx):,} | val={len(val_idx):,} | test={len(test_idx):,}")
    logger.info(f"Epochs × Batches:   {args.epochs} × {n_batches} = {args.epochs * n_batches:,} updates")
    logger.info("=" * 78)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    start_epoch = 1
    best_val_auc = 0.0
    history = {"loss": [], "val_auc": [], "val_ece": [], "psi_grad": []}
    store_p = Path(args.storepoint_path)

    if args.resume and store_p.exists():
        ckpt_resume = torch.load(store_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt_resume["model_state_dict"])
        optimizer.load_state_dict(ckpt_resume["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt_resume["scheduler_state_dict"])
        start_epoch = int(ckpt_resume["epoch"]) + 1
        best_val_auc = float(ckpt_resume.get("best_val_auc", 0.0))
        history = ckpt_resume.get("history", history)
        logger.info(f"Resumed from storepoint {store_p} at epoch {start_epoch} (best_val_auc={best_val_auc:.4f})")

    def build_storepoint(ep: int) -> dict:
        return {
            "epoch": ep,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "vocab_size": VOCAB_SIZE,
            "max_url_len": MAX_URL_LEN,
            "num_features": x_tab.shape[1],
            "num_relations": num_rel,
            "total_params": total_params,
            "best_val_auc": best_val_auc,
            "history": history,
        }

    rng = np.random.default_rng(42)
    t_start = time.time()
    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            perm = rng.permutation(len(train_idx))
            shuffled_train = train_idx[perm]
            epoch_loss = 0.0
            psi_grad_norm = 0.0
            t_ep = time.time()

            for step in range(n_batches):
                batch_seeds = shuffled_train[step * args.batch_size : (step + 1) * args.batch_size]
                sub_nodes, sub_ei, sub_et, n_seeds = sampler.sample_batch(batch_seeds, rng)

                bx_char = x_char[sub_nodes].to(DEVICE, non_blocking=True)
                bx_tab = x_tab[sub_nodes].to(DEVICE, non_blocking=True)
                by_seed = y[sub_nodes[:n_seeds]].to(DEVICE, non_blocking=True)

                optimizer.zero_grad()
                log_beliefs = model(bx_char, bx_tab, sub_ei.to(DEVICE), sub_et.to(DEVICE))
                eps = 0.08
                nll = F.nll_loss(log_beliefs[:n_seeds], by_seed)
                smooth = -log_beliefs[:n_seeds].mean(dim=-1).mean()
                loss = (1.0 - eps) * nll + eps * smooth
                loss.backward()

                if model.bp_layer.log_psi.grad is not None:
                    psi_grad_norm += float(model.bp_layer.log_psi.grad.norm().item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()
                epoch_loss += float(loss.item())

                if (step + 1) % max(1, n_batches // 2) == 0:
                    _atomic_save(build_storepoint(epoch - 1), store_p)

            scheduler.step()
            avg_loss = epoch_loss / n_batches
            avg_psi_grad = psi_grad_norm / n_batches

            val_res, val_log_b, val_y = evaluate_split(
                model, sampler, val_idx, x_char, x_tab, y, batch_size=args.batch_size * 2, seed=epoch
            )
            history["loss"].append(avg_loss)
            history["val_auc"].append(val_res.roc_auc)
            history["val_ece"].append(val_res.ece)
            history["psi_grad"].append(avg_psi_grad)
            last_completed_epoch = epoch

            logger.info(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] ({time.time() - t_ep:4.1f}s) | "
                f"Loss: {avg_loss:.4f} | |∇Ψ|: {avg_psi_grad:.4f} | "
                f"Val AUC: {val_res.roc_auc:.4f} | PR-AUC: {val_res.pr_auc:.4f} | "
                f"TPR@0.1%FPR: {val_res.tpr_01fpr:.4f} | ECE: {val_res.ece:.4f}"
            )

            _atomic_save(build_storepoint(epoch), store_p)

            if val_res.roc_auc >= best_val_auc:
                best_val_auc = val_res.roc_auc
                _atomic_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "vocab_size": VOCAB_SIZE,
                        "max_url_len": MAX_URL_LEN,
                        "num_features": x_tab.shape[1],
                        "num_relations": num_rel,
                        "total_params": total_params,
                        "best_val_auc": best_val_auc,
                    },
                    Path(args.output_path),
                )
    except KeyboardInterrupt:
        _atomic_save(build_storepoint(last_completed_epoch), store_p)
        logger.warning(f"\nInterrupted! Saved storepoint to {store_p} (completed epoch {last_completed_epoch}).")
        logger.warning(f"Resume anytime with: python scripts/train_industry.py --resume --epochs {args.epochs}")
        sys.exit(0)

    # Load best weights, calibrate temperature on val, and report final TEST metrics
    ckpt = torch.load(args.output_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, val_log_b, val_y = evaluate_split(model, sampler, val_idx, x_char, x_tab, y, batch_size=args.batch_size * 2, seed=99)
    best_t = fit_temperature_scaling(model, val_log_b, val_y)
    ckpt["model_state_dict"] = model.state_dict()
    ckpt["temperature"] = best_t
    _atomic_save(ckpt, Path(args.output_path))

    test_res, _, _ = evaluate_split(model, sampler, test_idx, x_char, x_tab, y, batch_size=args.batch_size * 2, seed=100)
    logger.info("=" * 78)
    logger.info(f"✓ TRAINING COMPLETE in {time.time() - t_start:.1f}s | Calibrated Temp T={best_t:.3f}")
    logger.info(
        f"✓ FINAL TEST METRICS → ROC-AUC: {test_res.roc_auc:.4f} | PR-AUC: {test_res.pr_auc:.4f} | "
        f"TPR@0.1%FPR: {test_res.tpr_01fpr:.4f} | ECE: {test_res.ece:.4f}"
    )
    logger.info(f"✓ Learned Ψ_r:\n{model.bp_layer.log_psi.detach().cpu().numpy()}")
    logger.info("=" * 78)

    # Save training curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        Path("results").mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        epochs_x = range(1, len(history["loss"]) + 1)
        axes[0].plot(epochs_x, history["loss"], marker="o", linewidth=1.5)
        axes[0].set_title("Training NLL Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs_x, history["val_auc"], marker="s", color="#2E7D32", linewidth=1.5)
        axes[1].set_title("Validation ROC-AUC (with BP)")
        axes[1].set_xlabel("Epoch")
        axes[1].grid(alpha=0.3)

        axes[2].plot(epochs_x, history["psi_grad"], marker="^", color="#D32F2F", linewidth=1.5)
        axes[2].set_title("BP Potential Gradient Norm |∇Ψ_r|")
        axes[2].set_xlabel("Epoch")
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("results/training_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved training curves -> results/training_curves.png")
    except Exception as e:
        logger.warning(f"Could not save training curves: {e}")


if __name__ == "__main__":
    main()
