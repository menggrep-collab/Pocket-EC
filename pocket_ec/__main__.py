"""Score complete EC paths from one or more pocket graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .attention import describe, level_weights, residue_labels
from .decoder import Candidates, Predictor
from .graph import collate, convert, to_device
from .standard import features


def load_model(path, device):
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    candidates = Candidates(raw["paths"])
    state = raw["state_dict"]
    width = state["geometry.delta.0.weight"].shape[0]
    key = raw["model_id"]
    # The original release predates the explicit scale field.
    scale = raw.get("scale", "250m-100m")
    model = Predictor(candidates, width, key == "expanded", scale=scale)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), candidates.paths, key, raw["threshold"]


def prepare(path, key, *, attention=False):
    with np.load(path, allow_pickle=False) as data:
        graph = dict(data)
    source = graph
    if "coords5" not in graph:
        graph = convert(graph)
    fields = ("aa", "coords5", "xyz14", "observed", "geometry_mask", "cb_source")
    aa, coords, xyz, obs, mask, cb = [torch.as_tensor(graph[k]) for k in fields]
    n = len(aa)
    if aa.is_floating_point() or cb.is_floating_point():
        raise ValueError("Residue and C-beta codes must be integers")
    standard = key.partition("-")[0] in ("train30", "train100")
    if not (
        11 <= n <= 253
        and aa.shape == cb.shape == (n,)
        and coords.shape == (n, 5, 3)
        and xyz.shape == (n, 14, 3)
        and obs.shape == mask.shape == (n, 14)
        and torch.isfinite(coords).all()
        and torch.isfinite(xyz).all()
        and ((aa >= 0) & (aa <= (19 if standard else 20))).all()
        and ((cb >= 0) & (cb <= 2)).all()
    ):
        raise ValueError(
            f"Invalid pocket dimensions, residue codes or coordinates for {key}"
        )
    if obs.dtype != torch.bool or mask.dtype != torch.bool or (mask & ~obs).any():
        raise ValueError(
            "Expected boolean masks with geometry_mask contained in observed"
        )
    if not standard:
        from .features import features as build
    else:
        build = features
    nodes, index, edges = build(
        aa.long(), coords.float(), xyz.float(), obs, mask, cb.long()
    )
    item = dict(
        aa=aa.long(),
        coords5=coords.float(),
        node_geom=nodes,
        edge_index=index,
        edge_geom=edges,
    )
    if attention:
        item["residues"] = residue_labels(source, aa.tolist())
    return item


def rank(probabilities, threshold):
    order = np.argsort(-probabilities, kind="stable")
    selected = [int(i) for i in order if float(probabilities[i]) >= threshold]
    return order[:10], selected or [int(order[0])]


@torch.inference_mode()
def predict(bundle, path, device, full=False, *, attention=False):
    model, paths, key, threshold = bundle
    graph = prepare(path, key, attention=attention)
    capture = [] if attention else None
    batch = to_device(collate([graph]), device)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" or key == "expanded",
    ):
        edges = model(batch, capture=capture)
    p = model.tree.accumulate(edges)[-1].exp()[0].cpu().numpy()
    if not np.isclose(p.sum(dtype=float), 1, atol=1e-5):
        raise ValueError("Invalid path distribution")
    top, chosen = rank(p, threshold)
    names = [".".join(map(str, x)) for x in paths]
    winner = paths[top[0]]
    result = dict(
        input=path.name,
        model=key,
        threshold=threshold,
        top1=names[top[0]],
        selected=[names[i] for i in chosen],
        top10=[dict(ec=names[i], probability=float(p[i])) for i in top],
        conditionals=[
            float(edge[0, model.tree.index[winner[:k]][1]].exp())
            for k, edge in enumerate(edges, 1)
        ],
    )
    if full:
        result["probabilities"] = dict(zip(names, p.tolist()))
    if attention:
        indices = [model.tree.prefix_index[winner[:k]] for k in range(4)]
        weights = level_weights(capture, indices, batch.valid)
        result["attention"] = dict(
            ec=result["top1"], residues=describe(graph["residues"], weights)
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("graphs", nargs="+", type=Path)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument(
        "--all", action="store_true", help="Include every complete path probability"
    )
    cli.add_argument(
        "--attention",
        action="store_true",
        help="Include per-residue L1 through L4 attention for the top complete EC path",
    )
    args = cli.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    bundle = load_model(args.weights, device)
    for path in args.graphs:
        print(
            json.dumps(
                predict(bundle, path, device, args.all, attention=args.attention),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
