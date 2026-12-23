"""Extract a predicted or manually selected pocket from a PDB or mmCIF chain."""

import argparse
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

from .atoms import THREE
from .graph import SLOTS


def extract(source, chain, selection=None, *, detector=None):
    if (selection is None) == (detector is None):
        raise ValueError("Choose either a residue selection or a pocket detector")
    parser = MMCIFParser if source.suffix.lower() in (".cif", ".mmcif") else PDBParser
    model = parser(QUIET=True).get_structure("input", str(source))[0]
    residues = []
    found = set()
    positions = []
    if chain not in model:
        raise ValueError(f"Chain {chain!r} not found in the first model")
    sequence_index = 0
    for residue in model[chain]:
        hetero, number, insertion = residue.id
        key = str(number) + insertion.strip()
        if hetero.strip():
            continue
        sequence_index += 1
        if detector is not None:
            if residue.resname not in THREE or not all(
                atom in residue for atom in ("N", "CA", "C", "O")
            ):
                continue
        elif key not in selection:
            continue
        if residue.resname not in THREE:
            raise ValueError(f"Non-standard residue {key}")
        residues.append(residue)
        positions.append(sequence_index)
        found.add(key)
    if selection is not None and found != selection:
        raise ValueError(f"Unresolved author residue IDs: {sorted(selection - found)}")
    n = len(residues)
    if n < 11 or (selection is not None and n > 253):
        raise ValueError("Select 11 to 253 unique pocket residues")
    aa = np.array([THREE.index(r.resname) for r in residues], dtype=np.int64)
    xyz = np.zeros((n, 14, 3), dtype=np.float32)
    obs = np.zeros((n, 14), dtype=bool)
    for i, residue in enumerate(residues):
        for atom in residue:
            slot = SLOTS[aa[i]].get(atom.name.encode())
            if slot is None or atom.element != atom.name[0]:
                continue
            if slot >= 4 and (atom.occupancy or 0) <= 0:
                continue
            xyz[i, slot] = atom.coord
            obs[i, slot] = True
    if not obs[:, :4].all() or not np.isfinite(xyz).all():
        raise ValueError("Require finite coordinates and N, CA, C, O at each site")
    coords = xyz[:, :5].copy()
    ca = coords[:, 1]
    b, c = ca - coords[:, 0], coords[:, 2] - ca
    virtual = ca - 0.58273431 * np.cross(b, c) + 0.56802827 * b - 0.54067466 * c
    missing = ~obs[:, 4]
    coords[missing, 4] = virtual[missing]
    mask = obs.copy()
    flipped = obs[:, 4] & (np.linalg.det(xyz[:, [0, 2, 4]] - ca[:, None]) <= 0)
    mask[flipped, 4:] = False
    arrays = dict(
        aa=aa,
        chain=np.asarray(chain),
        author_residue_id=np.asarray(
            [str(r.id[1]) + r.id[2].strip() for r in residues]
        ),
        coords5=coords,
        xyz14=xyz,
        observed=obs,
        geometry_mask=mask,
        cb_source=np.where(flipped, 0, 1 + missing.astype(np.int64)),
    )
    if detector is not None:
        from .pythia import score

        probabilities = score(detector, aa, coords, positions)
        keep = probabilities >= 0.60
        count = int(keep.sum())
        if not 11 <= count <= 253:
            raise ValueError(
                f"Pythia selected {count} residues at 0.60. Pocket-EC requires 11 to 253."
            )
        arrays["pythia_probability"] = probabilities
        arrays = {k: v[keep] if v.ndim else v for k, v in arrays.items()}
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--chain", required=True)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument(
        "--pythia-dir", type=Path, help="Path to the upstream pythia-pocket directory"
    )
    method.add_argument(
        "--residues",
        help="Comma-separated author IDs, e.g. 23,25,25A,...",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.pythia_dir:
        import torch
        from .pythia import load_detector

        torch.set_num_threads(min(4, torch.get_num_threads()))
        try:
            detector = load_detector(args.pythia_dir)
        except ImportError as exc:
            parser.error(
                f"{exc}. Install the optional dependencies with pip install '.[pythia]'"
            )
        arrays = extract(args.structure, args.chain, detector=detector)
    else:
        selection = {x.strip() for x in args.residues.split(",") if x.strip()}
        arrays = extract(args.structure, args.chain, selection)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(
        f"Saved {len(arrays['aa'])} residues from chain {args.chain} to {args.output}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
