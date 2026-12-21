"""Independent protein-only flow encoder and full-candidate EC classifier."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .atom_model import IDEAL, ProteinAtomHead, TemplateEncoding
from .geometry import gaussian_basis, masked_center, proper_frame
from .io import file_sha
from .refinement import ProteinRefinement


@dataclass(frozen=True)
class ModelConfig:
    width: int
    heads: int
    layers: int = 9
    rbf: int = 16
    expansion: int = 0
    ffn_extra: int = 0
    ec_width: int = 256
    ec_heads: int = 4
    ec_layers: int = 4
    shared: int = 256


@dataclass
class PocketBatch:
    aa: torch.Tensor
    coords: torch.Tensor
    valid: torch.Tensor


def collate(pockets, device, pad_to=None):
    if not pockets:
        raise ValueError("empty pocket batch")
    width = pad_to or max(len(graph.aa) for graph in pockets)
    aa = torch.full((len(pockets), width), 21, dtype=torch.long)
    coords = torch.zeros((len(pockets), width, 5, 3))
    for i, graph in enumerate(pockets):
        n = len(graph.aa)
        aa[i, :n] = torch.from_numpy(graph.aa)
        coords[i, :n] = torch.from_numpy(graph.coords)
    return PocketBatch(aa.to(device), coords.to(device), (aa != 21).to(device))


def mlp(source, hidden, target, activation=nn.SiLU):
    return nn.Sequential(nn.Linear(source, hidden), activation(), nn.Linear(hidden, target))


@dataclass
class EmptyCondition:
    pooled: torch.Tensor
    protein_only: bool = True


@dataclass
class FlowOutput:
    velocity: torch.Tensor
    hidden: torch.Tensor
    atoms: object = None
    residue_logits: torch.Tensor = None


class PocketBlock(nn.Module):
    """Reference residue attention with single-token cross attention folded into its bias."""
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.heads = config.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.cross_constant = nn.Parameter(torch.zeros(d))
        self.modulate = nn.Linear(d, 2 * d)
        self.norm1, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = mlp(d, 2 * d + config.ffn_extra, d)

    def forward(self, x, valid, bias, modulation):
        b, n, d = x.shape
        scale, offset = self.modulate(modulation).chunk(2, -1)
        z = self.norm1(x) * (1 + scale[:, None]) + offset[:, None]
        q, k, v = self.qkv(z).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=0.0)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d)) + self.cross_constant
        return torch.where(valid[..., None], x + self.ffn(self.norm3(x)), 0)


class PocketFlowBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, rbf = config.width, config.rbf
        self.checkpoint_blocks = False
        self.register_buffer("radial_centers", torch.linspace(0, 8, rbf))
        self.register_buffer("frequency", 2 * torch.pi * torch.logspace(0, 6, 16, base=2))
        self.residue = nn.Embedding(22, d, padding_idx=21)
        self.time = mlp(32, d, d)
        self.local_geometry = mlp(rbf + 2, d, d)
        self.bias = nn.Linear(rbf + 2, config.heads)
        self.blocks = nn.ModuleList(PocketBlock(config) for _ in range(config.layers))
        self.geometry_weight = nn.Linear(rbf + 2, 1)
        self.left = nn.Linear(d, 8)
        self.right = nn.Linear(d, 8)
        self.weight = nn.Linear(8, 1)
        nn.init.normal_(self.weight.weight, std=0.02)
        nn.init.zeros_(self.weight.bias)

    def forward(self, x, state, time, valid, condition, protein_context):
        vector = x[:, :, None] - x[:, None, :]
        distance = vector.norm(dim=-1)
        spacing = self.radial_centers[1] - self.radial_centers[0]
        rbf = gaussian_basis(distance, self.radial_centers, spacing)
        radial = torch.cat((rbf, distance[..., None], torch.log1p(distance[..., None])), dim=-1)
        pair = valid[:, :, None] & valid[:, None, :] & ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        count = pair.sum(-1, keepdim=True).clamp_min(1)
        local = (radial * pair[..., None]).sum(-2) / count
        angle = time[:, None] * self.frequency
        modulation = condition.pooled + self.time(torch.cat((angle.sin(), angle.cos()), -1))
        h = self.residue(state) + modulation[:, None] + self.local_geometry(local) + protein_context
        h = torch.where(valid[..., None], h, 0)
        bias = self.bias(radial).permute(0, 3, 1, 2).masked_fill(~valid[:, None, None, :], -torch.inf)
        for block in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                h = checkpoint(block, h, valid, bias, modulation, use_reentrant=False)
            else:
                h = block(h, valid, bias, modulation)
        scalar = self.geometry_weight(radial).squeeze(-1)
        pair_h = self.left(h)[:, :, None, :] + self.right(h)[:, None, :, :]
        scalar = scalar + self.weight(F.silu(pair_h)).squeeze(-1)
        velocity = (vector * (scalar.float() * pair)[..., None]).sum(-2) / count
        return FlowOutput(masked_center(velocity, valid), h)


class PocketEncoder(nn.Module):
    scale = 5.0

    def __init__(self, config, pretrain=False):
        super().__init__()
        d = config.width
        self.pocket = PocketFlowBackbone(config)
        self.template_encoding = TemplateEncoding(d)
        self.task_embedding = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.task_embedding)
        self.atom_head = ProteinAtomHead(d, file_sha(IDEAL))
        self.refinement = ProteinRefinement(d, [config.expansion] * 3, [config.expansion] * 3)
        if pretrain:
            self.residue_logits = mlp(d, d, 20)
        else:
            # Template score projections only supervise masked residue recovery.
            del self.template_encoding.context
            del self.template_encoding.candidate

    def configure_memory(self, enabled, token_tile=512):
        self.pocket.checkpoint_blocks = enabled
        for site in (*self.refinement.atom_sites, *self.refinement.frame_sites):
            if site is not None:
                site.remat = enabled
                site.token_tile = token_tile

    def empty_condition(self, batch_size):
        return EmptyCondition(self.task_embedding.new_zeros(batch_size, len(self.task_embedding)))

    def predict_flow(self, x, state, time, valid, condition, noise):
        x = torch.where(valid[..., None], x.float(), 0)
        state = torch.where(valid, state, 21)
        noise = torch.where(valid[..., None, None], noise.float(), 0)
        chemistry = self.template_encoding
        template, pooled, candidates = chemistry()
        context = pooled[state.clamp_max(20)] + self.task_embedding
        flow = self.pocket(x, state, time, valid, condition, context)
        flow.atoms, local_context = self.atom_head(x * self.scale, state, valid, flow.hidden, noise, chemistry, template)
        if hasattr(self, "residue_logits"):
            flow.residue_logits = self.residue_logits(flow.hidden) + chemistry.score(flow.hidden + local_context, candidates)
            labels = flow.residue_logits.detach().argmax(-1)
        else:
            labels = state.clamp_max(20)
        flow.velocity, flow.atoms = self.refinement(x, time, flow.velocity, flow.atoms, flow.hidden,
                                                    labels, valid, self.atom_head, chemistry, template, self.scale)
        if not hasattr(self, "residue_logits"):
            flow.hidden = torch.where(valid[..., None], flow.hidden + local_context, 0)
        return flow

    def forward(self, batch):
        aa, xyz, valid = batch.aa, batch.coords.float(), batch.valid
        aa = torch.where(valid, aa, 21)
        xyz = torch.where(valid[..., None, None], xyz, 0)
        ca = xyz[..., 1, :]
        first, second = xyz[..., 2, :] - ca, xyz[..., 0, :] - ca
        basis = proper_frame(first, second)
        frame_valid = valid & (first.norm(dim=-1) > 1e-6) & (second.norm(dim=-1) > 1e-6)
        frame_valid = frame_valid & (torch.cross(first, second, dim=-1).norm(dim=-1) > 1e-6)
        basis = torch.where(frame_valid[..., None, None], basis, 0)
        x = masked_center(ca, valid) / self.scale
        time = torch.ones(len(aa), device=x.device, dtype=x.dtype)
        directions = basis.transpose(-1, -2)[..., :2, :]
        flow = self.predict_flow(x, aa, time, valid, self.empty_condition(len(aa)), directions)
        with torch.autocast(device_type=x.device.type, enabled=False):
            velocity = (flow.velocity.float()[..., None, :] @ basis).squeeze(-2)
            relative = basis.transpose(-1, -2) @ flow.atoms.frame.float()
            predicted_valid = flow.atoms.frame[..., 2].norm(dim=-1) > 0.5
            relative = torch.where((frame_valid & predicted_valid)[..., None, None], relative, 0)
            chi_valid = self.atom_head.geometry.chi_valid[aa.clamp_max(20)] & frame_valid[..., None]
            chi = torch.where(chi_valid[..., None], flow.atoms.torsions.float(), 0)
            return torch.cat((flow.hidden.float(), velocity, relative.flatten(-2),
                              chi.flatten(-2), chi_valid.float()), -1)


class ECEncoder(nn.Module):
    def __init__(self, config, candidates):
        super().__init__()
        width = config.ec_width
        self.words = nn.ModuleList(nn.Embedding(len(words) + 1, width) for words in candidates.words)
        self.cls = nn.Parameter(torch.zeros(width))
        self.position = nn.Parameter(torch.empty(5, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, config.ec_heads, 4 * width, activation="gelu",
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.blocks = nn.ModuleList(layer if i == 0 else nn.TransformerEncoderLayer(
            width, config.ec_heads, 4 * width, activation="gelu", dropout=0.1,
            batch_first=True, norm_first=True) for i in range(config.ec_layers))
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        x = torch.stack([self.cls.expand(len(tokens), -1),
                         *(emb(tokens[:, i]) for i, emb in enumerate(self.words))], dim=1) + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
