"""Geometric features with a backbone-only representation for unknown residues."""
import math
import torch
from . import standard
from .standard import unit, cb_sources

EXISTS = torch.cat((standard.EXISTS, torch.arange(14)[None,:]<4))
SIDE = EXISTS.clone()
SIDE[:,:4] = False
FLAGS = torch.cat((standard.FLAGS,torch.zeros(1,14,3,dtype=torch.bool)))
CHI = torch.cat((standard.CHI,torch.zeros(1,4,4,dtype=torch.long)))
SWAP = torch.cat((standard.SWAP,torch.arange(14)[None,:]))
IDENTITY = torch.cat((torch.eye(20),torch.zeros(1,20)))


def torsions(aa,xyz,ok):
    row=torch.arange(len(aa))[:,None,None]
    indices=CHI[aa]
    def measure(ix):
        a,b,c,d=xyz[row,ix].unbind(2)
        axis,valid=unit(c-b)
        u,good=unit(torch.cross(b-a,axis,dim=-1))
        v,other=unit(torch.cross(axis,d-c,dim=-1))
        valid=valid&good&other&ok[row,ix].all(-1)
        pair=torch.stack(((torch.cross(u,v,dim=-1)*axis).sum(-1),(u*v).sum(-1)),-1)
        return pair*valid[...,None],valid
    left,lmask=measure(indices)
    right,rmask=measure(SWAP[aa][row,indices])
    count=lmask.long()+rmask.long()
    return torch.cat(((left+right)/count.clamp_min(1)[...,None],(count>0)[...,None]),-1).flatten(1)


def features(aa,coords5,xyz14,observed,geometry_mask,cb_source,chunk=512):
    """CPU FP32 transform on one unpadded graph. Only edge chunks use 14x14 matrices."""
    coords=coords5.float().clone()
    cb_source = torch.where(aa<20,cb_source,0)
    ok=EXISTS[aa]&observed.bool()&geometry_mask.bool()&torch.isfinite(xyz14).all(-1)
    source=(cb_source==1)&ok[:,4]
    virtual=(cb_source==2)&~observed[:,4]
    ok[:,4]=source
    xyz=xyz14.float().masked_fill(~ok[...,None],0)
    coords[:,4]=torch.where(source[:,None],xyz[:,4],coords[:,4])
    five=torch.isfinite(coords).all(-1)
    five[:,4] &= source|virtual
    coords.masked_fill_(~five[...,None],0)
    ca=coords[:,1]
    first,axis_x_valid=unit(coords[:,2]-ca)
    n=coords[:,0]-ca
    second,axis_y_valid=unit(n-first*(first*n).sum(-1,keepdim=True))
    fv=axis_x_valid&axis_y_valid&five[:,:3].all(1)
    frame=torch.stack((first,second,torch.cross(first,second,dim=-1)),-1)*fv[:,None,None]
    side=SIDE[aa]&ok
    donor,acceptor,aromatic=FLAGS[aa].unbind(-1)
    coverage=side.sum(1)/SIDE[aa].sum(1).clamp_min(1)
    subsets=torch.stack((side,side&donor,side&acceptor,side&aromatic),1)
    centers=(subsets.float()@xyz)/subsets.sum(-1,keepdim=True).clamp_min(1)
    points=torch.cat((coords[:,4:5],centers),1)
    valid=torch.cat((five[:,4:5],subsets.any(-1)),1)
    direction,nonzero=unit(points-ca[:,None])
    axis,axis_ok=unit(ca.mean(0)-ca)
    toward=valid&nonzero&axis_ok[:,None]
    local_ok=valid&fv[:,None]
    local=(points-ca[:,None])@frame/5
    dist=torch.cdist(ca,ca,compute_mode="donot_use_mm_for_euclid_dist")
    other=~torch.eye(len(aa),dtype=torch.bool)
    bins=torch.bucketize(dist,torch.tensor([4.,6.,8.,10.,12.,16.,20.]),right=True)
    density=torch.stack([((bins==k)&other).sum(-1) for k in range(8)],1)/max(len(aa)-1,1)
    a,b=torch.triu_indices(5,5,1)
    node=torch.cat(((coords[:,a]-coords[:,b]).norm(dim=-1)*(five[:,a]&five[:,b])/5,
                    torsions(aa,xyz,ok),
                    torch.cat((local*local_ok[...,None],local_ok[...,None]),-1).flatten(1),
                    torch.stack(((direction*axis[:,None]).sum(-1)*toward,toward),-1).flatten(1),
                    density,torch.stack((fv,source,virtual,coverage),1)),1)
    i,j=((dist>0)&(dist<=12)&other).nonzero(as_tuple=True)
    d,_=unit(ca[j]-ca[i])
    r=dist[i,j]
    blocks=[(torch.cdist(coords[i],coords[j],compute_mode="donot_use_mm_for_euclid_dist")*
             (five[i,:,None]&five[j,None,:])/5).flatten(1),
            (-.5*(r[:,None]-torch.arange(16)).square()).exp(),
            (d[:,None]@frame[i]).squeeze(1),(-d[:,None]@frame[j]).squeeze(1),
            (frame[i].transpose(1,2)@frame[j]).flatten(1),fv[i,None],fv[j,None]]
    for k in (0,1):
        w=direction[:,k]
        vi,vj=(valid&nonzero)[i,k],(valid&nonzero)[j,k]
        blocks.append(torch.stack(((w[i]*d).sum(1)*vi,-(w[j]*d).sum(1)*vj,
                                   (w[i]*w[j]).sum(1)*vi*vj,vi,vj,vi&vj),1))
    contacts=[]
    pair_counts=[]
    for start in range(0,len(i),chunk):
        x,y=i[start:start+chunk],j[start:start+chunk]
        delta=torch.cdist(xyz[x],xyz[y],compute_mode="donot_use_mm_for_euclid_dist")
        fields=[]
        for left,right,limit in ((ok,ok,5),(side,side,5),(donor&ok,acceptor&ok,3.5),(acceptor&ok,donor&ok,3.5)):
            good=left[x,:,None]&right[y,None,:]
            best=delta.masked_fill(~good,torch.inf).amin((1,2))
            usable=best.isfinite()
            fields.extend((best.masked_fill(~usable,0)/5,best<=limit,usable))
        contacts.append(torch.stack(fields,1))
        pair_counts.append(((delta<=5)&ok[x,:,None]&ok[y,None,:]).sum((1,2)))
    pairs=torch.cat(pair_counts) if pair_counts else r.new_empty(0)
    blocks.extend((torch.cat(contacts) if contacts else r.new_empty((0,12)),
                   IDENTITY[aa[j]],torch.stack((source[i],source[j],coverage[i],coverage[j],
                                                    pairs.float().log1p()/math.log(197)),1)))
    edge=torch.cat(blocks,1)
    assert node.shape==(len(aa),64) and edge.shape==(len(i),107)
    assert node.isfinite().all() and edge.isfinite().all()
    return node,torch.stack((i,j)),edge
