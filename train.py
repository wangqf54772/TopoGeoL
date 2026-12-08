import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch
from torch.nn import functional as F

from model import TopoGeoL, propagation


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the TopoGeoL main experiment once (warm-start binary DTI).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, choices=("BindingDB", "KIBA"))
    parser.add_argument("--seed", required=True, type=int, help="Training seed; use 0–9 for the paper protocol")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Parent of the dataset directories")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"), help="Parent of dataset/seed result folders")
    parser.add_argument("--device", default="auto", help="PyTorch device, e.g. cuda:0 or cpu; auto prefers CUDA")

    model = parser.add_argument_group("Model")
    model.add_argument("--hidden-dim", type=int, default=256, help="Shared node width d")
    model.add_argument("--hops", type=int, default=5, help="Maximum propagation hop K")
    model.add_argument("--pe-dim", type=int, default=10, help="Graph positional encoding width")
    model.add_argument("--heads", type=int, default=8, help="CSTM attention heads")
    model.add_argument("--dropedge", type=float, default=0.2, help="Train-time DTI edge drop probability")
    model.add_argument("--beta", type=float, default=0.7, help="SARF same-type context coefficient")
    model.add_argument("--temperature", type=float, default=0.1, help="SARF cosine softmax temperature")

    train = parser.add_argument_group("Training")
    train.add_argument("--lr", type=float, default=0.005, help="Base learning rate for the AdamW parameter group")
    train.add_argument("--weight-decay", type=float, default=0.0005, help="AdamW weight decay")
    train.add_argument("--epochs", type=int, default=200, help="Maximum training epochs")
    train.add_argument("--warmup-epochs", type=int, default=10, help="Linear learning-rate warmup epochs")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if min(args.hidden_dim, args.hops, args.pe_dim, args.heads, args.epochs) < 1 or args.hidden_dim % args.heads:
        parser.error("sizes must be positive and --hidden-dim must be divisible by --heads")
    if args.warmup_epochs < 0:
        parser.error("epoch counts must be nonnegative")
    if not 0 <= args.dropedge <= 1:
        parser.error("dropedge must be in [0, 1]")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.temperature)):
        parser.error("learning rate and temperature must be positive and finite")
    if not all(math.isfinite(v) and v >= 0 for v in (args.weight_decay, args.beta)):
        parser.error("weight decay and beta must be nonnegative and finite")
    return args


def load_features(path, width):
    table = torch.load(path, map_location="cpu", weights_only=True)
    ids, features = table["ids"], table["embeddings"]
    if ids.dtype != torch.long or ids.ndim != 1 or ids.numel() == 0:
        raise ValueError(f"{path}: expected a nonempty int64 ID vector")
    index = {key: row for row, key in enumerate(ids.tolist())}
    if (len(index) != ids.numel() or features.shape != (ids.numel(), width)
            or not features.is_floating_point() or not torch.isfinite(features).all()):
        raise ValueError(f"{path}: expected unique IDs and one finite {width}-d vector per ID")
    return features.float(), index


def fixed_split(path, drug_index, target_index, split_seed):
    n_targets = len(target_index)
    with path.open(newline="", encoding="utf-8") as handle:
        positives = np.array(sorted({
            drug_index[int(e["drug_id"])] * n_targets + target_index[int(e["target_id"])]
            for e in csv.DictReader(handle)
        }), dtype=np.int64)
    unobserved = np.setdiff1d(np.arange(len(drug_index) * n_targets), positives, assume_unique=True)
    n = positives.size
    if not 0 < n <= unobserved.size:
        raise ValueError(f"{path}: insufficient positive pairs or unobserved negatives")
    rng = np.random.RandomState(split_seed)
    negatives = rng.choice(unobserved, size=n, replace=False)
    order = rng.permutation(2 * n)
    flat = np.concatenate((positives, negatives))[order]
    pairs = torch.from_numpy(np.column_stack(np.divmod(flat, n_targets)))
    labels = torch.from_numpy((order < n).astype(np.float32))
    train_end = int(0.7 * len(labels))
    val_end = train_end + int(0.1 * len(labels))
    splits = [(pairs[a:b], labels[a:b]) for a, b in (
        (0, train_end), (train_end, val_end), (val_end, len(labels))
    )]
    if any(y.unique().numel() != 2 for _, y in splits):
        raise ValueError("Each split must contain both labels")
    return splits


def laplacian_pe(graph, dim, split_seed):
    n = graph.shape[0]
    if dim + 1 >= n:
        raise ValueError("PE requires --pe-dim + 1 < number of nodes")
    row, col = graph.indices().numpy()
    inv_degree = 1.0 / np.sqrt(np.bincount(row, minlength=n))
    adjacency = sp.csr_matrix((inv_degree[row] * inv_degree[col], (row, col)), shape=(n, n))
    laplacian = sp.eye(n, format="csr") - adjacency
    start = np.random.default_rng(split_seed).standard_normal(n)
    eigenvalues, vectors = eigsh(laplacian, k=dim + 1, which="SA", tol=1e-2, v0=start)
    pe = vectors[:, np.argsort(eigenvalues)[1:]]
    peaks = pe[np.argmax(np.abs(pe), axis=0), np.arange(dim)]
    pe *= np.where(peaks < 0, -1, 1)
    return torch.from_numpy(pe.astype(np.float32))


def build_muon_groups(model, args):
    parameters = list(model.parameters())
    adamw_ids = {id(model.type_gates), id(model.scorer[-1].weight)}
    hidden = [p for p in parameters if p.ndim == 2 and id(p) not in adamw_ids]
    hidden_ids = {id(p) for p in hidden}
    remaining = [p for p in parameters if id(p) not in hidden_ids]
    muon_lr = 10 * args.lr
    return (
        (torch.optim.AdamW(remaining, lr=args.lr, weight_decay=args.weight_decay), args.lr),
        (torch.optim.Muon(hidden, lr=muon_lr, weight_decay=0.01,
                          momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="original"), muon_lr),
    )


def learning_rate_factor(args, epoch):
    if epoch <= args.warmup_epochs:
        return epoch / args.warmup_epochs
    start = max(1, args.warmup_epochs)
    progress = (epoch - start) / max(1, args.epochs - start)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def evaluate(model, inputs, graph, split, threshold):
    pairs, labels = split
    scores = model.score(*model.encode(*inputs, graph), pairs).sigmoid().cpu().numpy()
    labels = labels.cpu().numpy()
    predicted = scores >= threshold
    return {
        "acc": accuracy_score(labels, predicted),
        "auroc": roc_auc_score(labels, scores),
        "aupr": average_precision_score(labels, scores),
        "f1": f1_score(labels, predicted, zero_division=0),
    }


def main():
    args = parse_args()
    split_seed = 0
    result_path = args.output_dir / args.dataset / f"seed-{args.seed}" / "metrics.json"
    if result_path.exists():
        raise SystemExit(f"Result already exists: {result_path}. Use a different --output-dir to rerun.")
    device = torch.device(args.device if args.device != "auto" else (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    ))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; check the GPU driver or pass --device cpu.")
    torch.manual_seed(args.seed)

    data = args.data_dir / args.dataset
    drug, drug_index = load_features(data / "unimol.pt", 512)
    target, target_index = load_features(data / "protbert_bfd.pt", 1024)
    n_drugs, n_targets = len(drug), len(target)
    n_nodes = n_drugs + n_targets
    train, val, test = fixed_split(data / "positives.csv", drug_index, target_index, split_seed)
    train_pairs, train_labels = train
    positives = train_pairs[train_labels == 1]
    graph = propagation(positives, n_drugs, n_nodes)
    pe = laplacian_pe(graph, args.pe_dim, split_seed)
    graph = graph.to(device)
    inputs = tuple(x.to(device) for x in (drug, target, pe))
    pairs, labels = train_pairs.to(device), train_labels.to(device)
    positives = positives[torch.argsort(positives[:, 0] * n_targets + positives[:, 1])].to(device)
    val, test = ((p.to(device), y) for p, y in (val, test))
    bce_targets = torch.lerp(labels, torch.full_like(labels, 0.5), 0.05)

    positive_mask = torch.zeros((n_drugs, n_targets), dtype=torch.bool, device=device)
    positive_mask[positives[:, 0], positives[:, 1]] = True
    drug_anchors, target_anchors = positive_mask.any(1), positive_mask.any(0)
    model = TopoGeoL(args).to(device)
    optimizer_groups = build_muon_groups(model, args)
    print(f"{args.dataset} seed={args.seed} split_seed={split_seed} device={device} "
          f"optimizer=muon lr={args.lr} muon_lr={10 * args.lr} "
          f"pairs={len(pairs)}/{len(val[0])}/{len(test[0])} train_positives={len(positives)}", flush=True)

    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        lr_factor = learning_rate_factor(args, epoch)
        for optimizer, base_lr in optimizer_groups:
            optimizer.param_groups[0]["lr"] = base_lr * lr_factor
            optimizer.zero_grad(set_to_none=True)
        train_graph = graph
        if args.dropedge:
            # Draw once per undirected edge per epoch; re-normalize after dropping.
            keep = torch.rand(len(positives), device=device) >= args.dropedge
            train_graph = propagation(positives[keep], n_drugs, n_nodes)
        z = model.encode(*inputs, train_graph)
        bce = F.binary_cross_entropy_with_logits(model.score(*z, pairs), bce_targets)
        mpil = model.mpil(*z, positive_mask, drug_anchors, target_anchors)
        loss = bce + 0.1 * min(1.0, epoch / 10) * mpil
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for optimizer, _ in optimizer_groups:
            optimizer.step()

        model.eval()
        validation = evaluate(model, inputs, graph, val, threshold=0.5)
        print(f"epoch={epoch:3d} lr={args.lr * lr_factor:.6g} bce={bce.item():.6f} mpil={mpil.item():.6f} "
              f"val_auroc={validation['auroc']:.6f}", flush=True)
        if best is None or validation["auroc"] > best[1]["auroc"]:
            best = epoch, validation, deepcopy(model.state_dict())
        if epoch - best[0] >= 40:
            break

    best_epoch, best_validation, best_state = best
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, inputs, graph, test, threshold=0.5)
    result = {
        "args": vars(args), "optimizer": "muon", "device": str(device),
        "epochs_ran": epoch, "best_epoch": best_epoch,
        "validation": best_validation, "test": test_metrics,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)
        handle.write("\n")
    print(f"best_epoch={best_epoch} test={test_metrics}\nSaved {result_path}")


if __name__ == "__main__":
    main()
