"""Residue cross-attention along the winning complete EC path."""

import math

import numpy as np
import torch

from .atom_templates import RESIDUES


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def residue_labels(graph, codes):
    """Keep author IDs distinct from sequence positions and input row indices."""
    n = len(codes)
    rows = [
        dict(node_index=i, aa=(RESIDUES + "X")[code]) for i, code in enumerate(codes)
    ]
    for field, cast in (
        ("position", int),
        ("label_seq_id", int),
        ("author_residue_id", _text),
        ("pythia_probability", float),
    ):
        if field in graph:
            values = graph[field]
            if values.shape != (n,):
                raise ValueError(f"Expected one {field} per pocket residue")
            for row, value in zip(rows, values):
                row[field] = cast(value)
    if "chain" in graph:
        for row, chain in zip(rows, np.broadcast_to(graph["chain"], (n,))):
            row["chain"] = _text(chain)
    atoms = graph.get("atoms")
    if (
        atoms is not None
        and "author_residue_id" not in graph
        and {"auth_seq_id", "icode"} <= set(atoms.dtype.names or ())
    ):
        primary_ca = atoms["primary"] & (atoms["name"] == b"CA")
        for node, atom in zip(graph["atom_node"][primary_ca], atoms[primary_ca]):
            code = _text(atom["icode"]).strip()
            suffix = "" if code in (".", "?") else code
            rows[node]["author_residue_id"] = _text(atom["auth_seq_id"]) + suffix
    return rows


def level_weights(capture, prefix_indices, valid):
    """Return four distributions over valid nodes of one input pocket."""
    indices = torch.as_tensor(prefix_indices, device=valid.device)
    layers = []
    with torch.autocast(device_type=valid.device.type, enabled=False):
        for queries, keys in capture:
            q = queries.index_select(2, indices).float()
            scores = (q @ keys.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
            layers.append(
                scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
            )
        weights = torch.stack(layers, dim=1).mean((1, 2))[0, :, valid[0]]
    weights = weights.cpu().numpy()
    if not np.allclose(weights.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid residue attention distribution")
    return weights


def describe(rows, weights):
    """Attach fractional attention and one-based mean rank in input order."""
    means = weights.mean(axis=0, dtype=np.float64)
    ranks = np.argsort(-means, kind="stable").argsort() + 1
    for i, row in enumerate(rows):
        row.update({f"L{k + 1}": float(w) for k, w in enumerate(weights[:, i])})
        row.update(mean=float(means[i]), rank=int(ranks[i]))
    return rows
