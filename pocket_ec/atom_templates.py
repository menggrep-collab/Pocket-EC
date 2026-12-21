"""Standard heavy-atom templates of the 20 peptide residues."""

from collections import deque

RESIDUES = "ARNDCQEGHILKMFPSTWYV"
BACKBONE = ("N", "CA", "C", "O")
SCHEMA = "peptide_standard_heavy_atoms"
SLOTS = 14

# Chains encode connectivity only. Ring closures have their own chain.
SIDECHAINS = {
    "A": "CA CB", "R": "CA CB CG CD NE CZ NH1;CZ NH2",
    "N": "CA CB CG OD1;CG ND2", "D": "CA CB CG OD1;CG OD2",
    "C": "CA CB SG", "Q": "CA CB CG CD OE1;CD NE2",
    "E": "CA CB CG CD OE1;CD OE2", "G": "",
    "H": "CA CB CG;CG ND1 CE1 NE2 CD2 CG", "I": "CA CB CG1 CD1;CB CG2",
    "L": "CA CB CG CD1;CG CD2", "K": "CA CB CG CD CE NZ",
    "M": "CA CB CG SD CE", "F": "CA CB CG;CG CD1 CE1 CZ CE2 CD2 CG",
    "P": "CA CB CG CD N", "S": "CA CB OG", "T": "CA CB OG1;CB CG2",
    "W": "CA CB CG;CG CD1 NE1 CE2 CD2 CG;CD2 CE3 CZ3 CH2 CZ2 CE2",
    "Y": "CA CB CG;CG CD1 CE1 CZ CE2 CD2 CG;CZ OH", "V": "CA CB CG1;CB CG2",
}
CHI_CHAINS = {
    "R": "N CA CB CG CD NE CZ", "N": "N CA CB CG OD1", "D": "N CA CB CG OD1",
    "C": "N CA CB SG", "Q": "N CA CB CG CD OE1", "E": "N CA CB CG CD OE1",
    "H": "N CA CB CG ND1", "I": "N CA CB CG1 CD1", "L": "N CA CB CG CD1",
    "K": "N CA CB CG CD CE NZ", "M": "N CA CB CG SD CE", "F": "N CA CB CG CD1",
    "P": "N CA CB CG CD", "S": "N CA CB OG", "T": "N CA CB OG1",
    "W": "N CA CB CG CD1", "Y": "N CA CB CG CD1", "V": "N CA CB CG1",
}
SYMMETRY = {
    "D": (("OD1", "OD2"),), "E": (("OE1", "OE2"),), "R": (("NH1", "NH2"),),
    "F": (("CD1", "CD2"), ("CE1", "CE2")), "Y": (("CD1", "CD2"), ("CE1", "CE2")),
    "L": (("CD1", "CD2"),), "V": (("CG1", "CG2"),),
}
AROMATIC = {
    "F": "CG CD1 CE1 CZ CE2 CD2", "Y": "CG CD1 CE1 CZ CE2 CD2",
    "H": "CG ND1 CE1 NE2 CD2", "W": "CG CD1 NE1 CE2 CD2 CE3 CZ3 CH2 CZ2",
}
DONORS = {
    "R": "NE NH1 NH2", "N": "ND2", "C": "SG", "Q": "NE2", "H": "ND1 NE2",
    "K": "NZ", "S": "OG", "T": "OG1", "W": "NE1", "Y": "OH",
}
ACCEPTORS = {
    "D": "OD1 OD2", "N": "OD1", "C": "SG", "Q": "OE1", "E": "OE1 OE2",
    "H": "ND1 NE2", "K": "NZ", "M": "SD", "S": "OG", "T": "OG1", "Y": "OH",
}
STATE_DEPENDENT = {
    "C": "SG", "D": "OD1 OD2", "E": "OE1 OE2", "H": "ND1 NE2", "K": "NZ",
    "R": "NE NH1 NH2", "Y": "OH",
}


def peptide_templates():
    result = {}
    for aa in RESIDUES:
        chains = [chain.split() for chain in SIDECHAINS[aa].split(";")]
        side = [name for chain in chains for name in chain if name not in BACKBONE]
        names = (*BACKBONE, *dict.fromkeys(side))
        index = {name: i for i, name in enumerate(names)}
        aromatic = set(AROMATIC.get(aa, "").split())
        edges = {("N", "CA"): 1.0, ("CA", "C"): 1.0, ("C", "O"): 2.0}
        for chain in chains:
            for left, right in zip(chain, chain[1:]):
                delocalized = (aa in "DE" and left == ("CG" if aa == "D" else "CD") and right.startswith("O")
                               or aa == "R" and left == "CZ" and right.startswith("NH"))
                amide_carbonyl = (aa == "N" and right == "OD1" or aa == "Q" and right == "OE1")
                edges[left, right] = (1.5 if {left, right} <= aromatic or delocalized
                                      else 2.0 if amide_carbonyl else 1.0)
        distance, frontier = {"CA": 0}, deque(["CA"])
        while frontier:
            name = frontier.popleft()
            for left, right in edges:
                neighbor = right if name == left else left if name == right else None
                if neighbor is not None and neighbor not in distance:
                    distance[neighbor] = distance[name] + 1
                    frontier.append(neighbor)
        chi = CHI_CHAINS.get(aa, "").split()
        swaps = {a: b for left, right in SYMMETRY.get(aa, ()) for a, b in ((left, right), (right, left))}
        donors = DONORS.get(aa, "").split() + ([] if aa == "P" else ["N"])
        acceptors = ACCEPTORS.get(aa, "").split() + ["O"]
        result[aa] = {
            "atoms": [{"name": name, "element": name[0], "backbone": name in BACKBONE,
                       "aromatic": name in aromatic, "donor_capability": name in donors,
                       "acceptor_capability": name in acceptors,
                       "state_dependent": name in STATE_DEPENDENT.get(aa, "").split(),
                       "bonds_to_ca": distance[name]} for name in names],
            "bonds": [(index[left], index[right], order) for (left, right), order in edges.items()],
            "chi": [[index[name] for name in chi[j:j + 4]] for j in range(len(chi) - 3)],
            "symmetry_permutations": [list(range(len(names)))] +
                ([[index[swaps.get(name, name)] for name in names]] if swaps else []),
        }
    return result
