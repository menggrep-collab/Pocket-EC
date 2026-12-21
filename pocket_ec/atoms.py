from .atom_templates import RESIDUES, peptide_templates
import numpy as np


TEMPLATES = peptide_templates()
ATOM_NAMES = {aa: frozenset(atom["name"] for atom in template["atoms"]) for aa, template in TEMPLATES.items()}
THREE = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()

BOUNDARIES = (0, 4, 8, 10, 16, 24, 32, 40, 60, 80)
FEATURES = ("element", "aromatic", "donor_capability", "acceptor_capability", "state_dependent")
TYPES = np.full((20, 14), -1, dtype=np.int64)
chemistry = sorted({tuple(a[k] for k in FEATURES) for t in TEMPLATES.values() for a in t["atoms"]})
for aa, t in TEMPLATES.items():
    for slot, a in enumerate(t["atoms"]):
        TYPES[RESIDUES.index(aa), slot] = chemistry.index(tuple(a[k] for k in FEATURES))
