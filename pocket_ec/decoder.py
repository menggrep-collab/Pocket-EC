"""Exact prefix-tree decoding over a trainable pocket and EC encoder."""
from collections import defaultdict
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


from .model import ECEncoder, ModelConfig, PocketEncoder, mlp





@dataclass(frozen=True)
class DecoderConfig:
    width: int = 1024
    heads: int = 16
    layers: int = 8
    ffn: int = 1840
    adapter_hidden: int = 456
    prediction_hidden: int = 1192


class PocketMemory(PocketEncoder):
    def forward(self, batch):
        # Observe the existing refinement projection before angle clamping.
        raw = []
        hook = self.refinement.atom_output.register_forward_hook(
            lambda _module, _args, result: raw.append(result.float())
        )
        try:
            state = super().forward(batch)
        finally:
            hook.remove()
        labels = torch.where(batch.valid, batch.aa, 21).clamp_max(20)
        exists = self.template_encoding.exists[labels] & batch.valid[..., None]
        applies = self.atom_head.geometry.downstream[labels] & exists[..., None, :]
        count = applies.sum(-1).clamp_min(1)
        chi = torch.stack([(projection.transpose(-1, -2) * applies).sum(-1) / count
                           for projection in raw]).asinh().mean(0)
        return torch.cat((state, chi), dim=-1)


class PrefixTree(nn.Module):
    """Integer lookups in frozen candidate order. MASK is word index zero."""

    def __init__(self, candidates):
        super().__init__()
        self.levels = (((),), *(tuple(sorted(p for p in candidates.descendants if len(p) == k))
                                 for k in range(1, 4)), candidates.paths)
        self.prefixes = sum(self.levels[:4], ())
        self.prefix_index = {p: i for i, p in enumerate(self.prefixes)}
        self.index = {p: (depth, i) for depth, paths in enumerate(self.levels) for i, p in enumerate(paths)}
        self.register_buffer("leaf_indices", torch.tensor([
            [self.index[p[:k]][1] for p in candidates.paths] for k in range(1, 5)
        ]), persistent=False)
        word_ids = [{part: i + 1 for i, part in enumerate(words)} for words in candidates.words]
        children = defaultdict(list)
        for depth, paths in enumerate(self.levels[1:]):
            for p in paths:
                children[p[:-1]].append(word_ids[depth][p[-1]])

        # A one-child parent's conditional probability is identically 1. The
        # reduced decoder also keeps every ancestor used by a branching parent.
        active = {p[:k] for p in self.prefixes if len(children[p]) > 1 for k in range(len(p) + 1)}
        active.add(())
        self.register_buffer("active", torch.tensor([i for i, p in enumerate(self.prefixes) if p in active]),
                             persistent=False)
        self.register_buffer("tokens", torch.tensor([
            [word_ids[k][p[k]] if k < len(p) else 0 for k in range(4)] for p in self.prefixes
        ]), persistent=False)
        self.register_buffer("depth", torch.tensor([len(p) for p in self.prefixes]), persistent=False)
        ancestry = [[self.prefix_index[p[:k]] if k <= len(p) else -1 for k in range(4)]
                    for p in self.prefixes]
        self.register_buffer("ancestry", torch.tensor(ancestry), persistent=False)
        active_positions = {p: i for i, p in enumerate(p for p in self.prefixes if p in active)}
        self.register_buffer("active_ancestry", torch.tensor([
            [active_positions[p[:k]] if k <= len(p) else -1 for k in range(4)]
            for p in self.prefixes if p in active
        ]), persistent=False)

        self.active_count = len(active)
        for depth, parents in enumerate(self.levels[:4]):
            width = max(len(children[p]) for p in parents)
            table = [children[p] + [0] * (width - len(children[p])) for p in parents]
            child_slots = {p: {value: i for i, value in enumerate(children[p])} for p in parents}
            parent_idx, flat, branch_slots = [], [], []
            branches = [p for p in parents if len(children[p]) > 1]
            branch_index = {p: i for i, p in enumerate(branches)}
            for p in self.levels[depth + 1]:
                parent = p[:-1]
                index = self.index[parent][1]
                slot = child_slots[parent][word_ids[depth][p[-1]]]
                parent_idx.append(index)
                flat.append(index * width + slot)
                branch_slots.append(branch_index[parent] * width + slot if parent in branch_index
                                    else len(branches) * width)
            buffers = {
                "children": table, "parent_idx": parent_idx, "flat": flat, "branch_slots": branch_slots,
                "branch_children": [table[self.index[p][1]] for p in branches],
                "branch_state": [active_positions[p] for p in branches],
            }
            for name, value in buffers.items():
                self.register_buffer(f"{name}_{depth}", torch.tensor(value, dtype=torch.long), persistent=False)

    def edges(self, states, words, reduced=False):
        """Return one conditional log probability for every node at levels 1–4."""
        result = []
        offset = 0
        for depth, (parents, embedding) in enumerate(zip(self.levels[:4], words)):
            if reduced:
                parent_states = states.index_select(1, getattr(self, f"branch_state_{depth}"))
                table = getattr(self, f"branch_children_{depth}")
                order = getattr(self, f"branch_slots_{depth}")
            else:
                parent_states = states[:, offset:offset + len(parents)]
                table = getattr(self, f"children_{depth}")
                order = getattr(self, f"flat_{depth}")
            offset += len(parents)
            if parent_states.shape[1] == 0:
                result.append(states.new_zeros((states.shape[0], order.numel()), dtype=torch.float32))
                continue
            logits = F.linear(parent_states, embedding.weight) / math.sqrt(embedding.embedding_dim)
            selected = logits.gather(-1, table.unsqueeze(0).expand(len(states), -1, -1)).float()
            selected = selected.masked_fill(table == 0, -torch.inf)
            logs = selected.log_softmax(dim=-1).flatten(1)
            if reduced:
                logs = F.pad(logs, (0, 1))
            result.append(logs.index_select(1, order))
        return tuple(result)

    def accumulate(self, conditionals):
        cumulative = []
        for depth, logs in enumerate(conditionals):
            if depth:
                logs = logs + cumulative[-1].index_select(1, getattr(self, f"parent_idx_{depth}"))
            cumulative.append(logs)
        return tuple(cumulative)


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.self_qkv = nn.Linear(d, 3 * d)
        self.self_out = nn.Linear(d, d)
        self.cross_q = nn.Linear(d, d)
        self.cross_kv = nn.Linear(d, 2 * d)
        self.cross_out = nn.Linear(d, d)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d) for _ in range(3))
        self.ffn = mlp(d, cfg.ffn, d, nn.GELU)

    def split_heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def self_attention(self, x, causal, ancestry, sparse):
        q, k, v = map(self.split_heads, self.self_qkv(self.norm1(x)).chunk(3, -1))
        if sparse:
            # Four gathers avoid a quadratic attention matrix. Compute the
            # four-way softmax in FP32 even when projections use BF16.
            index = ancestry.clamp_min(0).unbind(-1)
            logits = torch.stack([(q * k.index_select(2, i)).sum(-1, dtype=torch.float32)
                                  for i in index], dim=-1) / math.sqrt(q.shape[-1])
            weights = logits.masked_fill(ancestry < 0, -torch.inf).softmax(dim=-1).to(v.dtype)
            hidden = sum(v.index_select(2, i) * w.unsqueeze(-1) for i, w in zip(index, weights.unbind(-1)))
        else:
            hidden = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        return self.self_out(hidden.transpose(1, 2).flatten(-2))

    def forward(self, x, memory, valid, causal, ancestry, sparse, tile, capture=None):
        x = x + self.self_attention(x, causal, ancestry, sparse)
        k, v = map(self.split_heads, self.cross_kv(memory).chunk(2, -1))
        q = self.split_heads(self.cross_q(self.norm2(x)))
        if capture is not None:
            capture.append((q, k))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.cross_out(attended.transpose(1, 2).flatten(-2))
        return x + torch.cat([self.ffn(self.norm3(part)) for part in x.split(tile or x.shape[1], dim=1)], dim=1)


class Fusion(nn.Module):
    def __init__(self, pocket, config):
        super().__init__()
        d = config.width
        self.pocket_input = nn.Sequential(nn.LayerNorm(pocket.width + 28), nn.Linear(pocket.width + 28, d))
        self.prefix_input = mlp(pocket.ec_width, config.adapter_hidden, d, nn.GELU)
        self.depth = nn.Embedding(4, d)
        self.layers = nn.ModuleList(DecoderBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, config.prediction_hidden, bias=False), nn.GELU(),
                                  nn.Linear(config.prediction_hidden, pocket.ec_width, bias=False),
                                  nn.LayerNorm(pocket.ec_width))

    def forward(self, pocket, valid, prefixes, depth, ancestry, sparse=False, remat=False, tile=0, capture=None):
        memory = self.pocket_input(pocket)
        x = self.prefix_input(prefixes) + self.depth(depth).to(memory.dtype)
        x = x.to(memory.dtype).unsqueeze(0).expand(len(pocket), -1, -1)
        causal = None if sparse else (ancestry.clamp_min(0)[..., None] ==
                                      torch.arange(len(ancestry), device=ancestry.device)).logical_and(
                                          ancestry[..., None] >= 0).any(1)
        for layer in self.layers:
            arguments = (x, memory, valid, causal, ancestry, sparse, tile, capture)
            x = checkpoint(layer, *arguments, use_reentrant=False) if remat else layer(*arguments)
        return self.head(self.norm(x))



class Candidates:
    def __init__(self, paths):
        self.paths = tuple(tuple(p) for p in paths)
        if (not self.paths or len(set(self.paths)) != len(self.paths)
                or any(len(p) != 4 or any(type(x) is not int or x < 0 for x in p) for p in self.paths)):
            raise ValueError("unique complete numeric candidates required")
        descendants = defaultdict(list)
        for i, path in enumerate(self.paths):
            for depth in range(1, 5):
                descendants[path[:depth]].append(i)
        self.descendants = {key: tuple(indices) for key, indices in descendants.items()}
        self.words = tuple(tuple(sorted({p[k] for p in self.paths})) for k in range(4))
        leaf_tokens = [{value: i + 1 for i, value in enumerate(words)} for words in self.words]
        self.tokens = tuple(tuple(leaf_tokens[k][v] for k, v in enumerate(path)) for path in self.paths)


class Residual(nn.Module):
    def __init__(self,b):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(107,140,bias=False),nn.GELU())
        self.key=nn.Linear(140,8,bias=False)
        self.value=nn.Linear(140,64)
        self.norm=nn.LayerNorm(448)
        self.delta=nn.Sequential(nn.Linear(576,b,bias=False),nn.GELU(),nn.Linear(b,448,bias=False))
        nn.init.normal_(self.delta[-1].weight,std=.001)

    def forward(self,h,batch):
        z=self.edge(batch.edge_geom)
        scores=self.key(z).float()
        values=self.value(z).float().reshape(-1,8,8)
        # Rows of slots index only outgoing edges. A dummy value makes empty neighborhoods zero.
        slots=batch.slots
        packed=F.pad(scores,(0,0,1,0))[slots]
        weights=packed.masked_fill((slots==0)[...,None],-1e30).softmax(1)
        message=(F.pad(values,(0,0,0,0,1,0))[slots]*weights[...,None]).sum(1)
        x=torch.cat((self.norm(h),batch.node_geom,message.reshape(*h.shape[:2],64)),dim=-1)
        return (h+self.delta(x)).masked_fill(~batch.valid[...,None],0)



SMALL_DECODER = DecoderConfig(
    width=704, heads=11, ffn=1496, adapter_hidden=264, prediction_hidden=768
)
SMALL_POCKET = ModelConfig(448, 7, expansion=4344, ffn_extra=512)
ARCHITECTURES = {
    "50m-50m": (SMALL_POCKET, SMALL_DECODER),
    "50m-100m": (SMALL_POCKET, DecoderConfig()),
    "100m-100m": (ModelConfig(448, 7, expansion=4344, ffn_extra=6704), DecoderConfig()),
    "250m-100m": (ModelConfig(960, 15, expansion=9312, ffn_extra=3048), DecoderConfig()),
}


class Predictor(nn.Module):
    def __init__(self, candidates, bottleneck, expanded, scale="250m-100m"):
        super().__init__()
        if scale not in ARCHITECTURES:
            raise ValueError(f"Unknown Pocket-EC scale: {scale!r}")
        pocket, decoder = ARCHITECTURES[scale]
        self.scale = scale
        self.expanded = expanded
        self.tree = PrefixTree(candidates)
        interface = ModelConfig(448, 7)
        self.pocket = PocketMemory(pocket)
        self.pocket.configure_memory(False, 4096)
        self.ec = ECEncoder(interface, candidates)
        self.adapt = (
            nn.Identity() if pocket.width == interface.width else
            nn.Sequential(nn.LayerNorm(pocket.width), nn.Linear(pocket.width, interface.width))
        )
        self.geometry = Residual(bottleneck)
        self.fusion = Fusion(interface, decoder)

    def forward(self, batch, *, capture=None):
        nodes = self.pocket(batch)
        hidden = self.adapt(nodes[..., :-28])
        if self.expanded:
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                enriched = self.geometry(hidden.float(), batch)
        else:
            enriched = self.geometry(hidden, batch)
        memory = torch.cat((enriched, nodes[..., -28:]), -1)
        queries = self.ec(self.tree.tokens)[:, 0]
        hidden = self.fusion(memory, batch.valid, queries, self.tree.depth, self.tree.ancestry, capture=capture)
        return self.tree.edges(hidden, self.ec.words)
