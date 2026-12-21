"""Peptide templates and the sparse, protein-frame atom branch."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .atom_templates import RESIDUES, SLOTS, peptide_templates
from .geometry import dihedral_vectors, nearest_residues, proper_frame, proper_rotation_error
from .io import file_sha as file_sha256


IDEAL = Path(__file__).with_name("atom_ideal_geometry.json")
PRO = RESIDUES.index("P")


def gather_chi(xyz, indices):
    picked = xyz.gather(-2, indices.flatten(-2)[..., None].expand(*indices.shape[:-2], 16, 3))
    return picked.unflatten(-2, (4, 4))


def chi_vectors(xyz, indices):
    return dihedral_vectors(*gather_chi(xyz, indices).unbind(-2))


def rotation_exp(omega):
    """Right-handed local rotation with a finite derivative at zero."""
    x, y, z = omega.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    angle = omega.norm(dim=-1)[..., None, None]
    return (torch.eye(3, device=omega.device, dtype=omega.dtype)
            + torch.sinc(angle / torch.pi) * cross
            + 0.5 * torch.sinc(angle / (2 * torch.pi)).square() * (cross @ cross))


@dataclass
class ChiMixture:
    logits: torch.Tensor
    directions: torch.Tensor
    concentrations: torch.Tensor

    def most_likely(self):
        component = self.logits.argmax(-1)[..., None, None, None]
        return self.directions.gather(-3, component.expand(*self.logits.shape[:-1], 1, 4, 2)).squeeze(-3)

    def sample(self, draws):
        """Select one joint component and sample angles on a half-degree grid."""
        cdf = self.logits.softmax(-1).cumsum(-1)
        component = (draws[..., :1] > cdf).sum(-1).clamp_max(cdf.shape[-1] - 1)
        shape = self.logits.shape[:-1]
        direction = self.directions.gather(-3, component[..., None, None, None].expand(*shape, 1, 4, 2)).squeeze(-3)
        concentration = self.concentrations.gather(-2, component[..., None, None].expand(*shape, 1, 4)).squeeze(-2)
        grid = torch.arange(720, device=draws.device, dtype=draws.dtype) * (2 * torch.pi / 720) - torch.pi
        circular_cdf = (concentration[..., None] * grid.cos()).softmax(-1).cumsum(-1)
        index = (draws[..., 1:, None] > circular_cdf).sum(-1).clamp_max(len(grid) - 1)
        angle = torch.atan2(direction[..., 1], direction[..., 0]) + grid[index]
        return torch.stack((angle.cos(), angle.sin()), -1)

    def component_log_density(self, target, known):
        dot = (self.directions * target[..., None, :, :]).sum(-1).clamp(-1, 1)
        kappa = self.concentrations
        log_density = kappa * (dot - 1) - torch.special.i0e(kappa).log() - math.log(2 * math.pi)
        return self.logits.log_softmax(-1) + (log_density * known[..., None, :]).sum(-1)


class TemplateEncoding(nn.Module):
    def __init__(self, width, local_width=48):
        super().__init__()
        definitions = peptide_templates()
        features = torch.zeros(21, SLOTS, 11)
        exists = torch.zeros(21, SLOTS, dtype=torch.bool)
        bonds = torch.zeros(21, SLOTS, SLOTS)
        for r, aa in enumerate(RESIDUES + "?"):
            template = definitions[aa if aa != "?" else "G"]
            for a, atom in enumerate(template["atoms"]):
                features[r, a, "CNOS".index(atom["element"])] = 1
                for i, key in enumerate(("backbone", "aromatic", "donor_capability", "acceptor_capability", "state_dependent"), 4):
                    features[r, a, i] = float(atom[key])
                features[r, a, 9] = atom["bonds_to_ca"] / 8
                features[r, a, 10] = float(atom["name"] == "CA")
                exists[r, a] = True
            for a, b, order in template["bonds"]:
                bonds[r, a, b] = bonds[r, b, a] = order
        self.register_buffer("features", features)
        self.register_buffer("exists", exists)
        self.register_buffer("bond_order", bonds)
        self.input = nn.Linear(features.shape[-1], local_width)
        self.steps = nn.ModuleList(nn.Linear(2 * local_width, local_width) for _ in range(2))
        self.to_residue = nn.Linear(local_width, width)
        self.context = nn.Linear(width, local_width, bias=False)
        self.candidate = nn.Linear(local_width, local_width, bias=False)

    def forward(self):
        x = F.silu(self.input(self.features))
        adjacency = self.bond_order / self.bond_order.sum(-1, keepdim=True).clamp_min(1)
        for layer in self.steps:
            x = x + F.silu(layer(torch.cat((x, adjacency @ x), -1)))
        pooled = (x * self.exists[..., None]).sum(-2) / self.exists.sum(-1, keepdim=True)
        candidates = self.candidate(pooled[:20]) if hasattr(self, "candidate") else None
        return x, self.to_residue(pooled), candidates

    def score(self, hidden, candidates):
        return self.context(hidden) @ candidates.T / (candidates.shape[-1] ** .5)


class IdealGeometry(nn.Module):
    def __init__(self, expected_hash):
        super().__init__()
        if file_sha256(IDEAL) != expected_hash:
            raise ValueError("checkpoint requires a different ideal residue geometry table")
        ideals = json.loads(IDEAL.read_text())["residues"]
        xyz = torch.zeros(21, SLOTS, 3)
        chi = torch.zeros(21, 4, 4, dtype=torch.long)
        chi_valid = torch.zeros(21, 4, dtype=torch.bool)
        downstream = torch.zeros(21, 4, SLOTS, dtype=torch.bool)
        symmetry = torch.arange(SLOTS).repeat(21, 2, 1)
        templates = peptide_templates()
        for i, aa in enumerate(RESIDUES + "?"):
            aa = aa if aa != "?" else "G"
            tpl, ideal = templates[aa], ideals[aa]
            if [a["name"] for a in tpl["atoms"]] != ideal["atom_names"]:
                raise ValueError(f"ideal and chemical residue templates differ for {aa}")
            xyz[i, :len(tpl["atoms"])] = torch.tensor(ideal["xyz"])
            if len(tpl["symmetry_permutations"]) == 2:
                perm = tpl["symmetry_permutations"][1]
                symmetry[i, 1, :len(perm)] = torch.tensor(perm)
            for j, indices in enumerate(tpl["chi"]):
                chi[i, j] = torch.tensor(indices)
                chi_valid[i, j] = True
                if aa == "P":
                    continue  # Pro uses two closed-ring conformers.
                _, b, c, d = indices
                reachable = {c}
                for _ in tpl["atoms"]:
                    for left, right, _ in tpl["bonds"]:
                        if {left, right} == {b, c}:
                            continue
                        if left in reachable or right in reachable:
                            reachable.update((left, right))
                if b in reachable or d not in reachable:
                    raise ValueError(f"invalid rotatable residue bond for {aa}")
                downstream[i, j, sorted(reachable - {c})] = True
        pro_alt = torch.zeros(SLOTS, 3)
        pro_alt[:len(ideals["P"]["alternate_xyz"])] = torch.tensor(ideals["P"]["alternate_xyz"])
        self.register_buffer("xyz", xyz)
        self.register_buffer("chi", chi)
        self.register_buffer("chi_valid", chi_valid)
        self.register_buffer("downstream", downstream)
        self.register_buffer("symmetry", symmetry)
        self.register_buffer("ideal_chi", chi_vectors(xyz, chi))
        self.register_buffer("pro_alternate", pro_alt)

    def reconstruct(self, labels, torsions, oxygen, backbone, pro_logits):
        xyz = self.xyz[labels]
        chi = self.chi[labels]
        base = self.ideal_chi[labels]
        pair = torch.stack(((torsions * base).sum(-1),
                            torsions[..., 1] * base[..., 0] - torsions[..., 0] * base[..., 1]), -1)
        descendants = self.downstream[labels]
        for i in range(4):
            indices = chi[..., i, 1:3, None].expand(*labels.shape, 2, 3)
            b, c = xyz.gather(-2, indices).unbind(-2)
            axis = F.normalize(c - b, dim=-1, eps=1e-8)[..., None, :]
            displacement = xyz - c[..., None, :]
            projected = (displacement * axis).sum(-1, keepdim=True) * axis
            co, si = pair[..., i, :].unsqueeze(-2).unsqueeze(-2).unbind(-1)
            rotated = (c[..., None, :] + projected + co * (displacement - projected)
                       + si * torch.cross(axis.expand_as(displacement), displacement, dim=-1))
            xyz = torch.where(descendants[..., i, :, None], rotated, xyz)
        distribution = pro_logits.float().softmax(-1)
        select = F.one_hot(distribution.argmax(-1), 2).to(distribution.dtype)
        alt = (select + distribution - distribution.detach())[..., 1, None, None]
        xyz = torch.where((labels == PRO)[..., None, None], xyz + alt * (self.pro_alternate - xyz), xyz)

        # O has an independent azimuth around its parent CA–C direction.
        n, ca, c, o = xyz[..., :4, :].unbind(-2)
        fixed = getattr(self, "fixed_backbone_lengths", False)
        n_length = n.norm(dim=-1) if fixed else n.norm(dim=-1) + backbone[..., 0]
        n_angle = torch.atan2(n[..., 1], n[..., 0]) + backbone[..., 2]
        n_new = n_length[..., None] * torch.stack((n_angle.cos(), n_angle.sin(), torch.zeros_like(n_angle)), -1)
        c_new = c if fixed else torch.stack((c[..., 0] + backbone[..., 1], c[..., 1], c[..., 2]), -1)
        # Pro's ideal N and CA anchor the closed ring.
        n_new = torch.where((labels == PRO)[..., None], n, n_new)
        o_new = torch.cat((o[..., :1] + c_new[..., :1] - c[..., :1],
                           oxygen * o[..., 1:].norm(dim=-1, keepdim=True)), -1)
        return torch.cat((torch.stack((n_new, ca, c_new, o_new), -2), xyz[..., 4:, :]), -2)


@dataclass
class AtomicPrediction:
    frame: torch.Tensor
    torsions: torch.Tensor
    oxygen: torch.Tensor
    backbone: torch.Tensor
    pro_logits: torch.Tensor
    chi_mixture: ChiMixture = None


class ProteinAtomHead(nn.Module):
    def __init__(self, width, ideal_hash, neighbor_count=6, head=None):
        super().__init__()
        self.geometry = IdealGeometry(ideal_hash)
        self.neighbor_count = neighbor_count
        self.project = nn.Linear(width, 48)
        self.direction = nn.Sequential(nn.Linear(51, 48), nn.SiLU(), nn.Linear(48, 2))
        self.pose = nn.Linear(48, 15)
        self.atom_context = nn.Linear(48, 48, bias=False)
        self.atom_update = nn.Sequential(nn.Linear(48 * 3 + 1, 48), nn.SiLU(), nn.Linear(48, 48))
        self.to_residue = nn.Linear(48, width)
        kind = (head or {}).get("kind")
        self.frame_residual = None
        self.mixture_projection = None
        if kind == "frame_residual":
            self.frame_residual = nn.Sequential(nn.Linear(54, 48), nn.SiLU(), nn.Linear(48, 3))
            nn.init.zeros_(self.frame_residual[-1].weight)
            nn.init.zeros_(self.frame_residual[-1].bias)
        if kind == "chi_mixture":
            self.components = head["components"]
            self.concentration_low, self.concentration_high = head["concentration"]
            self.mixture_projection = nn.Linear(48, self.components * 5 + (self.components - 1) * 8)

    def predict(self, h, rel, dist, neighbor_valid, batch, neighbors, noise):
        features = torch.stack((dist / 10, torch.exp(-dist / 4), torch.log1p(dist) / 4), -1)
        w = self.direction(torch.cat((h[batch, neighbors], features), -1)).float() * neighbor_valid[..., None]
        with torch.autocast(device_type=rel.device.type, enabled=False):
            mean = torch.einsum("bnkh,bnkj->bnhj", w, rel) / neighbor_valid.sum(-1, keepdim=True).clamp_min(1)[..., None]
            frame = proper_frame(*(mean + 0.15 * noise.float()).unbind(-2))
        raw = self.pose(h).float()
        torsions = F.normalize(raw[..., :8].unflatten(-1, (4, 2)), dim=-1, eps=1e-8)
        oxygen = F.normalize(raw[..., 8:10], dim=-1, eps=1e-8)
        return AtomicPrediction(frame, torsions, oxygen, 0.12 * raw[..., 10:13].tanh(), raw[..., 13:])

    def local_xyz(self, labels, atom, torsions=None):
        torsions = atom.torsions if torsions is None else torsions
        pro = atom.pro_logits
        if atom.chi_mixture is not None:
            geometry = self.geometry
            conformers = torch.stack((geometry.ideal_chi[PRO], chi_vectors(geometry.pro_alternate, geometry.chi[PRO])))
            similarity = ((torsions[..., None, :, :] * conformers).sum(-1) * geometry.chi_valid[PRO]).sum(-1)
            # A small learned tie-breaker preserves the original proline pose parameters.
            pro = 8 * similarity + 0.01 * pro
        return self.geometry.reconstruct(labels, torsions, atom.oxygen, atom.backbone, pro)

    def forward(self, x, state, valid, hidden, noise, chemistry, atom_template):
        labels = state.clamp_max(20)
        h = F.silu(self.project(hidden))
        batch = torch.arange(len(x), device=x.device)[:, None, None]
        diff = x[:, None, :] - x[:, :, None]
        radii = diff.norm(dim=-1)
        neighbors, neighbor_valid = nearest_residues(radii, valid, self.neighbor_count)
        rel = x[batch, neighbors] - x[:, :, None]
        dist = rel.norm(dim=-1)
        atom = self.predict(h, rel, dist, neighbor_valid, batch, neighbors, noise)
        with torch.autocast(device_type=x.device.type, enabled=False):
            atomic = self.local_xyz(labels, atom) @ atom.frame.transpose(-1, -2) + x[..., None, :]
            present = chemistry.exists[labels] & valid[..., None]
            other = atomic[batch, neighbors]
            with torch.no_grad():
                pair_dist = torch.cdist(atomic[:, :, None].expand_as(other).contiguous(), other,
                                        compute_mode="donot_use_mm_for_euclid_dist")
                pair_dist = pair_dist.masked_fill(~present[batch, neighbors][..., None, :], torch.inf)
                within, nearest = pair_dist.min(-1)
                edge = neighbor_valid[..., None] & present[:, :, None] & (within < 5.)
            contact = other.gather(-2, nearest[..., None].expand(*nearest.shape, 3))
            radial = (contact - atomic[:, :, None]).norm(dim=-1)
            weight = torch.where(edge, torch.exp(-radial / 2), 0)
        features = atom_template[labels] + self.atom_context(h)[..., None, :]
        other_feats = features[batch, neighbors]
        neighbor_feats = other_feats.gather(-2, nearest[..., None].expand(*nearest.shape, features.shape[-1]))
        local = (neighbor_feats * weight[..., None]).sum(2) / edge.sum(2).clamp_min(1)[..., None]
        graph = chemistry.bond_order[labels]
        covalent = (graph @ features) / graph.sum(-1, keepdim=True).clamp_min(1)
        update = self.atom_update(torch.cat((features, covalent, local, weight.sum(2)[..., None]), -1))
        residue_update = (update * present[..., None]).sum(-2) / present.sum(-1, keepdim=True).clamp_min(1)
        h = h + residue_update
        prediction = self.predict(h, rel, dist, neighbor_valid, batch, neighbors, noise)
        if self.frame_residual is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                local_rel = (rel @ prediction.frame) / 10
                weight = neighbor_valid[..., None]
                features = (torch.cat((local_rel, local_rel.square()), -1) * weight).sum(-2)
                features = features / weight.sum(-2).clamp_min(1)
                omega = self.frame_residual(torch.cat((h.float(), features), -1))
                omega = omega * neighbor_valid.any(-1, keepdim=True)
                prediction.frame = prediction.frame @ rotation_exp(omega)
        if self.mixture_projection is not None:
            logits, concentration, extra = self.mixture_projection(h).float().split(
                (self.components, self.components * 4, (self.components - 1) * 8), -1)
            extra = F.normalize(extra.unflatten(-1, (self.components - 1, 4, 2)), dim=-1, eps=1e-8)
            directions = torch.cat((prediction.torsions[..., None, :, :], extra), -3)
            concentrations = self.concentration_low + (self.concentration_high - self.concentration_low) * concentration.sigmoid()
            prediction.chi_mixture = ChiMixture(logits, directions, concentrations.unflatten(-1, (self.components, 4)))
            prediction.torsions = prediction.chi_mixture.most_likely()
        return prediction, self.to_residue(residue_update)
