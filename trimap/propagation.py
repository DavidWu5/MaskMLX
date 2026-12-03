"""Sparse, bounded weighted geodesic propagation on a four-neighbor grid."""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def competing_costs(domain,fg,bg,rgb,affinity,limit=96.):
    """Two multi-source shortest-path distances in the candidate domain.

    Edges penalize image contrast; each destination also pays an opposing
    appearance cost. Sources are candidate pixels adjacent to provisional
    anchors. Unreachable pixels remain infinity.
    """
    ids=np.full(domain.shape,-1,np.int32)
    ids[domain]=np.arange(np.count_nonzero(domain),dtype=np.int32)
    n=int(domain.sum())
    out=[np.full(domain.shape,np.inf,np.float32) for _ in range(2)]
    if not n:return tuple(out)
    rows=[];cols=[];weights=[]
    for left,right in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
        valid=domain[left]&domain[right]
        a,b=ids[left][valid],ids[right][valid]
        diff=rgb[left][valid]-rgb[right][valid]
        cost=1+6*np.sqrt(np.sum(diff*diff,axis=1))
        rows.extend((a,b));cols.extend((b,a));weights.extend((cost,cost))
    row=np.concatenate(rows);col=np.concatenate(cols);base=np.concatenate(weights)
    aff=affinity[domain]
    for dest,seed,penalty in zip(out,(fg,bg),(1-aff,aff)):
        source=domain&ndi.binary_dilation(seed)
        if not source.any():continue
        graph=csr_matrix((base+3*penalty[col],(row,col)),shape=(n,n))
        dist=dijkstra(graph,directed=True,indices=ids[source],min_only=True,limit=limit)
        dest[domain]=dist.astype(np.float32)
    return tuple(out)
