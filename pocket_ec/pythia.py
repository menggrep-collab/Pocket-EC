"""Adapter for the upstream Wublab/Pythia pocket predictor."""

import hashlib
import importlib.util
import sys

import torch

from .graph import UPSTREAM


# Files from Wublab/Pythia, commit 400d89ff0bb1b66ec5906ba4843d17fe68ff2d44.
FILES = {
    "models.py": "a7a2b28950b68b316fb882905b66ae21d26657eb3bbd42e63b3211dec6c48208",
    "model_utils.py": "56862fb5f71258935d95fa44ecf2849f25f2e2c5ccebddeddad0df9cca21947a",
    "model-fl-b.pt": "db2227123df10c3abe3ccfde20f8db6c113f97fe8b002c4c17d787b4b30f197a",
}


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_detector(directory):
    for name, expected in FILES.items():
        path = directory / name
        data = path.read_bytes()
        if name.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"Unexpected {name}. Use the Pythia revision in the README."
            )
    # The upstream models file uses an absolute sibling import.
    previous = sys.modules.get("model_utils")
    sys.modules["model_utils"] = _module(directory / "model_utils.py")
    try:
        upstream = _module(directory / "models.py")
    finally:
        if previous is None:
            sys.modules.pop("model_utils", None)
        else:
            sys.modules["model_utils"] = previous
    if upstream.ALPHABET != UPSTREAM:
        raise ValueError("Unexpected Pythia amino acid order")
    model = upstream.MPNNModel(6, 128, 22, 27)
    state = torch.load(
        directory / "model-fl-b.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def score(model, aa, coords5, positions):
    """Score a single chain in FP32 using 32 nearest CA neighbors including self."""
    tokens = torch.as_tensor(aa, dtype=torch.long)
    nodes = torch.nn.functional.one_hot(tokens, len(UPSTREAM)).float()
    coords = torch.as_tensor(coords5, dtype=torch.float32)[:, [1, 4, 2, 0, 3]]
    pos = torch.as_tensor(positions, dtype=torch.long)
    ca = coords[:, 0]
    # Limit temporary distance matrices for long chains.
    neighbors = []
    for block in ca.split(512):
        distances = (block[:, None] - ca).square().sum(-1).sqrt()
        neighbors.append(distances.topk(min(32, len(ca)), largest=False).indices)
    index = torch.cat(neighbors)
    delta = coords[:, None, :, None, :] - coords[index][:, :, None, :, :]
    distances = delta.square().sum(-1).sqrt().flatten(2)
    offsets = (pos[index] - pos[:, None]).clamp(-32, 32)
    edges = torch.cat(
        [distances, offsets[..., None], torch.zeros_like(offsets[..., None])], -1
    )
    logits = model(nodes[None], edges[None], index[None], torch.ones(1, len(ca)))
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite pocket scores")
    return logits[0, :, 0].sigmoid().numpy()
