"""Uncertainty-driven patch selection with conservative context coverage."""
import numpy as np

def starts(length,tile,stride):
    if length<=tile: return [0]
    return sorted(set(list(range(0,length-tile+1,stride))+[length-tile]))

def grid_tiles(trimap,tile=1024,overlap=256):
    h,w=trimap.shape
    return [(x,y,min(x+tile,w),min(y+tile,h))
            for y in starts(h,tile,tile-overlap)
            for x in starts(w,tile,tile-overlap)
            if np.any(trimap[y:min(y+tile,h),x:min(x+tile,w)]==128)]

def core(box,shape,margin):
    h,w=shape; x,y,x1,y1=box
    return (x+(margin if x else 0),y+(margin if y else 0),
            x1-(margin if x1<w else 0),y1-(margin if y1<h else 0))

def covered(unknown,tiles,margin):
    remaining=unknown.copy()
    for box in tiles:
        x,y,x1,y1=core(box,unknown.shape,margin)
        remaining[y:y1,x:x1]=False
    return not remaining.any()

def plan_adaptive(trimap,tile=1024,overlap=256,cell=32,step=64):
    """Greedy weighted set cover of uncertain cells, with full context.
    Each occupied cell must fit in at least one tile's trusted core.
    Context is half the nominal overlap, except at actual image edges.
    The old grid is retained when adaptive packing cannot improve it.
    """
    assert tile>overlap>=0 and step>0 and cell>0
    h,w=trimap.shape; unknown=trimap==128
    if not unknown.any(): return [],{'strategy':'empty','grid':0,'adaptive':0}
    baseline=grid_tiles(trimap,tile,overlap)
    margin=overlap//2
    ys=np.arange(0,h,cell); xs=np.arange(0,w,cell)
    counts=np.add.reduceat(np.add.reduceat(unknown,ys,axis=0,dtype=np.int32),xs,axis=1,dtype=np.int32)
    rows,cols=counts.shape
    yends=np.minimum(ys+cell,h); xends=np.minimum(xs+cell,w)
    boxes=[]; ranges=[]
    for y in starts(h,tile,step):
        for x in starts(w,tile,step):
            box=(x,y,min(x+tile,w),min(y+tile,h))
            l,t,r,b=core(box,(h,w),margin)
            c0=np.searchsorted(xs,l,'left'); c1=np.searchsorted(xends,r,'right')
            r0=np.searchsorted(ys,t,'left'); r1=np.searchsorted(yends,b,'right')
            if r0<r1 and c0<c1:
                boxes.append(box); ranges.append((r0,c0,r1,c1))
    rr=np.asarray(ranges,dtype=np.int32)
    chosen=[]; left=counts.copy()
    if len(rr):
        a,b,c,d=rr.T
        while left.any() and len(chosen)<len(baseline):
            integral=np.pad(left,((1,0),(1,0))).cumsum(0,dtype=np.int64).cumsum(1,dtype=np.int64)
            scores=integral[c,d]-integral[a,d]-integral[c,b]+integral[a,b]
            i=int(np.argmax(scores))
            if scores[i]<=0: break
            chosen.append(boxes[i]); left[a[i]:c[i],b[i]:d[i]]=0
    valid=not left.any() and covered(unknown,chosen,margin)
    if not valid or len(chosen)>=len(baseline):
        assert covered(unknown,baseline,margin),'Fixed grid lacks context coverage'
        return baseline,{'strategy':'grid fallback','grid':len(baseline),'adaptive':len(chosen)}
    return sorted(chosen,key=lambda b:(b[1],b[0])),{'strategy':'adaptive','grid':len(baseline),'adaptive':len(chosen)}
