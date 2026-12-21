"""Zero-centroid flow path and Euclidean graph reconstruction."""
import torch
import torch.nn.functional as F

MASK_ID, PAD_ID = 20, 21


def gaussian_basis(distance, centers, widths):
    return torch.exp(-0.5 * ((distance.float()[..., None] - centers.float()) / widths.float()).square())


def nearest_residues(distance, valid, k):
    allowed = valid[:, :, None] & valid[:, None, :]
    allowed = allowed & ~torch.eye(distance.shape[-1], device=distance.device, dtype=torch.bool)
    count = min(k + 1, distance.shape[-1])
    values, indices = distance.detach().masked_fill(~allowed, torch.inf).topk(count, largest=False)
    keep = torch.isfinite(values[..., :k])
    if count > k:
        # Discard the ambiguous shell at the k/k+1 boundary. All closer sites stay eligible.
        boundary = values[..., k:k + 1]
        keep = keep & ~torch.isclose(values[..., :k], boundary, atol=1e-5, rtol=0)
    return indices[..., :k], keep


def masked_center(x, valid):
    mask = valid[..., None]
    clean = torch.where(mask, x, 0)
    mean = clean.sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True).clamp_min(1)
    return torch.where(mask, clean - mean, 0)


def proper_frame(first, second):
    first = F.normalize(first.float(), dim=-1, eps=1e-8)
    second = second.float() - (second.float() * first).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-8)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def proper_rotation_error(predicted, reference):
    cross = predicted.float().transpose(-1, -2) @ reference.float()
    cosine = (cross.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
    sine = torch.stack((cross[..., 2, 1] - cross[..., 1, 2], cross[..., 0, 2] - cross[..., 2, 0],
                        cross[..., 1, 0] - cross[..., 0, 1]), -1).norm(dim=-1) * 0.5
    # The (0,0) case can only occur at padded or degenerate sites.
    cosine = torch.where((sine == 0) & (cosine == 0), 1, cosine)
    return torch.atan2(sine, cosine)


def dihedral_vectors(a, b, c, d):
    axis = F.normalize(c - b, dim=-1, eps=1e-8)
    first, last = a - b, d - c
    first = F.normalize(first - (first * axis).sum(-1, keepdim=True) * axis, dim=-1, eps=1e-8)
    last = F.normalize(last - (last * axis).sum(-1, keepdim=True) * axis, dim=-1, eps=1e-8)
    cosine = (first * last).sum(-1)
    sine = (torch.cross(first, last, dim=-1) * axis).sum(-1)
    return torch.stack((cosine, sine), -1)
