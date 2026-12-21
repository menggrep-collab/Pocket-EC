"""Convert one user-selected pocket from PDB or mmCIF to a numeric NPZ."""

import argparse
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

from .atoms import THREE
from .graph import SLOTS


def extract(source, chain, selection):
    parser = MMCIFParser if source.suffix.lower() in (".cif", ".mmcif") else PDBParser
    model = parser(QUIET=True).get_structure("input", str(source))[0]
    residues = []
    found = set()
    for residue in model[chain]:
        hetero, number, insertion = residue.id
        key = str(number) + insertion.strip()
        if hetero.strip() or key not in selection:
            continue
        if residue.resname not in THREE:
            raise ValueError(f"Non-standard residue {key}")
        residues.append(residue)
        found.add(key)
    if found != selection:
        raise ValueError(f"Unresolved author residue IDs: {sorted(selection - found)}")
    n = len(residues)
    if not 11 <= n <= 253:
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
    return dict(
        aa=aa,
        coords5=coords,
        xyz14=xyz,
        observed=obs,
        geometry_mask=mask,
        cb_source=np.where(flipped, 0, 1 + missing.astype(np.int64)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--chain", required=True)
    parser.add_argument(
        "--residues",
        required=True,
        help="Comma-separated author IDs, e.g. 23,25,25A,...",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selection = {x.strip() for x in args.residues.split(",") if x.strip()}
    arrays = extract(args.structure, args.chain, selection)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
