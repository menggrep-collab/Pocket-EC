"""Checked HIT graph conversion, shared by preprocessing and single-pocket inference."""
import numpy as np
import torch

from .atoms import THREE, TEMPLATES
from .atom_templates import RESIDUES
from .features import cb_sources, features

UPSTREAM = "ARNDCQEGHILKMFPSTWYVX-"
SLOTS = [{a["name"].encode():i for i,a in enumerate(TEMPLATES[letter]["atoms"])} for letter in RESIDUES]
SLOTS.append({name:i for i,name in enumerate((b"N",b"CA",b"C",b"O"))})
BACKBONE = (b"N",b"CA",b"C",b"O",b"CB")


def verify_graph(graph, entry=None):
    n = len(graph["aa"])
    x = graph["coords"]
    pos = graph["position"]
    if not 11<=n<=253 or x.shape!=(n,5,3) or not np.isfinite(x).all():
        raise ValueError("invalid backbone or graph size")
    if entry is not None:
        assert entry["n"]==n and np.array_equal(graph["label_seq_id"],pos+entry["offset"])
    assert np.all(pos>=1) and np.all(graph["label_seq_id"]>=1) and len(np.unique(pos))==n
    assert np.all((graph["prob"]>=.6)&(graph["prob"]<=1))
    tokens = [UPSTREAM.index(a) if a in UPSTREAM else 20 for a in graph["aa"]]
    assert np.array_equal(np.eye(22,dtype=np.float32)[tokens],graph["node_feat"])
    src,dst = graph["edge_index"]
    e = graph["edge_feat"]
    assert e.shape==(len(src),27) and min(src.min(),dst.min())>=0 and max(src.max(),dst.max())<n
    assert np.array_equal(np.sort(src[src==dst]),np.arange(n)) and np.bincount(src).max()<=32
    points=x[:,[1,4,2,0,3]]
    distances=np.sqrt(((points[src,:,None]-points[dst,None,:])**2).sum(-1)).reshape(-1,25)
    assert np.allclose(distances,e[:,:25],rtol=0,atol=1e-4)
    assert not e[:,26].any() and np.array_equal(e[:,25],(pos[dst]-pos[src]).clip(-32,32))
    a,j = graph["atoms"],graph["atom_node"]
    assert len(a)==len(j) and np.array_equal(np.unique(j),np.arange(n))
    assert np.isfinite(a["xyz"]).all() and np.array_equal(a["position"],pos[j])
    for i,name in enumerate(BACKBONE):
        primary = (a["name"]==name)&a["primary"]
        expected = np.flatnonzero(~graph["virtual_cb"]) if i==4 else np.arange(n)
        assert np.array_equal(np.sort(j[primary]),expected) and np.array_equal(a["xyz"][primary],x[j[primary],i])


def atom_targets(graph):
    coords = graph["coords"]
    n = len(coords)
    a,j = graph["atoms"],graph["atom_node"]
    primary = a["primary"]
    ca = primary & (a["name"]==b"CA")
    names = a["resname"][ca][np.argsort(j[ca])].tolist()
    residues = np.full(n,20,dtype=np.int64)
    for i,letter in enumerate(graph["aa"]):
        if letter in RESIDUES:
            code = RESIDUES.index(letter)
            if names[i]==THREE[code].encode() or (letter=="M" and names[i]==b"MSE"):
                residues[i]=code
    xyz = np.zeros((n,14,3),dtype=np.float32)
    observed = np.zeros((n,14),dtype=bool)
    for idx in np.flatnonzero(primary):
        node = j[idx]
        name = a["name"][idx]
        slot = SLOTS[residues[node]].get(name)
        if slot is None or a["element"][idx].upper()!=name[:1]:
            continue
        if slot>=4 and not a["occupancy"][idx]>0:
            continue
        if observed[node,slot]:
            raise ValueError("duplicate primary atom")
        xyz[node,slot]=a["xyz"][idx]
        observed[node,slot]=True
    assert observed[:,:4].all() and np.array_equal(coords[:,:4],xyz[:,:4])
    assert not observed[graph["virtual_cb"],4].any()
    mask = observed.copy()
    flipped = observed[:,4] & (np.linalg.det(xyz[:,[0,2,4]]-xyz[:,1:2])<=0)
    mask[flipped,4:]=False
    return dict(aa=residues,coords5=coords,xyz14=xyz,observed=observed,geometry_mask=mask,
                chirality=flipped)


def convert(graph, entry=None):
    verify_graph(graph,entry)
    arrays = atom_targets(graph)
    aa,coords,xyz,obs,mask = [torch.from_numpy(arrays[k]) for k in ("aa","coords5","xyz14","observed","geometry_mask")]
    cb = cb_sources(coords,xyz,obs,mask,torch.from_numpy(graph["virtual_cb"]))
    assert (cb[torch.from_numpy(graph["virtual_cb"])]==2).all()
    cb[aa==20]=0
    nodes,edges,edge = features(aa,coords,xyz,obs,mask,cb)
    arrays.update(cb_source=cb.numpy(),node_geom=nodes.numpy(),edge_index=edges.numpy(),edge_geom=edge.numpy())
    return arrays


from typing import NamedTuple

class Batch(NamedTuple):
    aa:torch.Tensor
    coords:torch.Tensor
    valid:torch.Tensor
    node_geom:torch.Tensor
    edge_geom:torch.Tensor
    slots:torch.Tensor


def collate(graphs,pad_to=None):
    width=pad_to or max(len(g["aa"]) for g in graphs)
    b=len(graphs)
    aa=torch.full((b,width),21,dtype=torch.long)
    coords=torch.zeros(b,width,5,3)
    nodes=torch.zeros(b,width,64)
    indices=[]
    for i,g in enumerate(graphs):
        n=len(g["aa"])
        aa[i,:n]=g["aa"]
        coords[i,:n]=g["coords5"]
        nodes[i,:n]=g["node_geom"]
        indices.append(g["edge_index"][0]+i*width)
    row=torch.cat(indices)
    counts=torch.bincount(row,minlength=b*width)
    slots=torch.zeros(b*width,max(int(counts.max()),1),dtype=torch.long)
    order=torch.argsort(row,stable=True)
    ordered=row[order]
    pos=torch.arange(len(row))-(counts.cumsum(0)-counts)[ordered]
    slots[ordered,pos]=order+1
    return Batch(aa,coords,aa!=21,nodes,torch.cat([g["edge_geom"] for g in graphs]),slots)


def to_device(batch,device):
    return Batch(*(t.to(device,non_blocking=True) for t in batch))
