from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import masked_center, nearest_residues
from .atom_model import rotation_exp

class Expansion(nn.Module):
    """Add the wide branch once. Contraction tiles sum before the residual is added."""
    def __init__(self, d, h):
        super().__init__()
        self.up = nn.Linear(d, h)
        self.down = nn.Linear(h, d, bias=False)
        nn.init.zeros_(self.down.weight)
        self.token_tile = 0
        self.hidden_tile = 0
        self.remat = False

    def contract(self, x):
        width = self.up.out_features
        cut = self.hidden_tile or width
        if cut >= width:
            return self.down(F.silu(self.up(x)))
        partial = []
        for i in range(0, width, cut):
            mid = F.silu(F.linear(x, self.up.weight[i:i+cut], self.up.bias[i:i+cut]))
            term = F.linear(mid, self.down.weight[:, i:i+cut])
            partial.append(term.float())
        return partial[0] if len(partial) == 1 else sum(partial)

    def forward(self, x, valid):
        shape = x.shape
        source = x[valid] if valid is not None else x.reshape(-1, shape[-1])
        if not len(source):
            return x
        source = F.layer_norm(source, (shape[-1],))
        width = self.token_tile or len(source)
        parts = []
        for part in source.split(width):
            if self.remat and torch.is_grad_enabled() and self.training:
                parts.append(checkpoint(self.contract, part, use_reentrant=False))
            else:
                parts.append(self.contract(part))
        delta = torch.cat(parts).to(x.dtype)
        if valid is None:
            return x + delta.reshape(shape)
        return x + torch.zeros_like(x).masked_scatter(valid[..., None], delta)


def add_site(site, x, valid):
    return x if site is None else site(x, valid)


def limited(x, cap):
    return x * (cap / x.norm(dim=-1, keepdim=True).clamp_min(cap))


def neighbors(ca, valid):
    radius = (ca[:, :, None] - ca[:, None, :]).detach().norm(dim=-1)
    return nearest_residues(radius, valid, 6)


class ProteinRefinement(nn.Module):
    def __init__(self, d, frame, atom):
        super().__init__()
        self.frame_input = nn.Linear(13, d)
        self.frame_output = nn.Linear(d, 6)
        self.atom_input = nn.Linear(103, d)
        self.atom_output = nn.Linear(d, 4)
        for layer in (self.frame_output, self.atom_output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.frame_sites = nn.ModuleList(Expansion(d, h) if h else None for h in frame)
        self.atom_sites = nn.ModuleList(Expansion(d, h) if h else None for h in atom)

    def frame_step(self, ca, frame, hidden, ids, exists, batch, valid, i):
        with torch.autocast(device_type=ca.device.type, enabled=False):
            delta = ca[batch, ids] - ca[:, :, None, :]
            radius = delta.norm(dim=-1)
            orient = frame.transpose(-1, -2)[:, :, None] @ frame[batch, ids]
            local = (delta[..., None, :] @ frame[:, :, None]).squeeze(-2)
            pair = torch.cat((local / 10., orient.flatten(-2), radius[..., None] / 10.), dim=-1)
            weights = torch.where(exists, torch.exp(-radius / 4.), 0.)
            average = (pair * weights[..., None]).sum(-2) / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        z = hidden + self.frame_input(average)
        z = add_site(self.frame_sites[i], z, valid)
        shift, omega = self.frame_output(z).float().split(3, dim=-1)
        shift = limited(shift, 2./3)
        omega = limited(omega, .30/3)
        with torch.autocast(device_type=ca.device.type, enabled=False):
            translation = (shift[..., None, :] @ frame.transpose(-1, -2)).squeeze(-2)
            next_frame = frame @ rotation_exp(omega)
        return masked_center(translation, valid), torch.where(valid[..., None, None], next_frame, frame)

    def atom_step(self, ca, atom, hidden, labels, exists, ids, physical, batch, head, template, i):
        frame = atom.frame
        with torch.autocast(device_type=ca.device.type, enabled=False):
            local = head.local_xyz(labels, atom)
            xyz = local @ frame.transpose(-1, -2) + ca[..., None, :]
            other = xyz[batch, ids]
            with torch.no_grad():
                distance = torch.cdist(xyz[:, :, None].expand_as(other).contiguous(), other,
                                       compute_mode="donot_use_mm_for_euclid_dist")
                distance.masked_fill_(~exists[batch, ids][..., None, :], torch.inf)
                near, index = distance.min(-1)
                contact = physical[..., None] & exists[:, :, None, :] & (near < 5.)
            neighbor = other.gather(-2, index[..., None].expand(*index.shape, 3))
            delta = neighbor - xyz[:, :, None]
            d = delta.norm(dim=-1)
            weight = torch.where(contact, (-d/2.).exp(), 0.)
            weight = weight / weight.sum(2, keepdim=True).clamp_min(1e-12)
            movement = (delta * weight[..., None]).sum(2) @ frame
        features = template[labels]
        # Gather the template of the selected atom without materializing a pair-template tensor.
        nr = labels[batch, ids][..., None].expand_as(index)
        other_template = template[nr, index]
        feature_mean = (other_template * weight[..., None]).sum(2)
        occupancy = contact.sum(2) / physical.sum(2, keepdim=True).clamp_min(1)
        channels = torch.cat((features, feature_mean, local / 10., movement / 10., occupancy[..., None]), dim=-1)
        z = hidden[..., None, :] + self.atom_input(channels)
        z = add_site(self.atom_sites[i], z, exists)
        a = self.atom_output(z).float().transpose(-1, -2)
        applies = head.geometry.downstream[labels] & exists[..., None, :]
        counts = applies.sum(-1)
        chi = (a * applies).sum(-1) / counts.clamp_min(1)
        chi = torch.where(counts > 0, chi.clamp(-.50/3, .50/3), 0.)
        u, v = atom.torsions.unbind(-1)
        c, s = chi.cos(), chi.sin()
        return replace(atom, torsions=torch.stack((u*c-v*s, v*c+u*s), dim=-1))

    def forward(self, x, time, velocity, atom, hidden, labels, valid, head, chemistry, template, scale):
        if not x.shape[1]:
            return velocity, atom
        actual = chemistry.exists[labels] & valid[..., None]
        frame = atom.frame.float()
        time = time[:, None, None]
        for i in range(3):
            ca = (x + (1-time)*velocity)*scale
            ix, keep = neighbors(ca, valid)
            b = torch.arange(len(x), device=x.device)[:, None, None]
            shift, frame = self.frame_step(ca, frame, hidden, ix, keep, b, valid, i)
            velocity = velocity + shift / scale
            atom = replace(atom, frame=frame)
            ca = (x + (1-time)*velocity)*scale
            ix, keep = neighbors(ca, valid)
            atom = self.atom_step(ca, atom, hidden, labels, actual, ix, keep, b, head, template, i)
        return velocity, atom
