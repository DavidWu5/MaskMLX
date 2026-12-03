"""Evidence-first trimap: classify only after semantic and appearance analysis."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .affinity import affinities,ridge_affinity
from .features import ridges
from .propagation import competing_costs
from .constraints import classify


def resize(a,size,nearest=False):
    im=Image.fromarray(np.asarray(a,bool) if nearest else np.asarray(a,np.float32))
    return np.asarray(im.resize(size,Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR))


def _semantic(binary,probability,evidence,size):
    mask=resize(binary,size,True)
    p=resize(probability,size) if probability is not None else mask.astype(np.float32)
    if evidence is None:
        g=p;local=p;covered=np.zeros_like(mask);conflict=covered
    else:
        g=resize(evidence.global_probability,size)
        local=resize(evidence.local_probability,size)
        covered=resize(evidence.coverage,size,True)
        conflict=resize(evidence.conflict,size,True)
    if not all(np.isfinite(a).all() and a.min()>=0 and a.max()<=1 for a in (p,g,local)):
        raise ValueError('Invalid semantic evidence')
    inside=ndi.distance_transform_edt(mask).astype(np.float32)
    outside=ndi.distance_transform_edt(~mask).astype(np.float32)
    dist=np.where(mask,inside,outside)
    scale=max(size)/2880
    radius=max(3,12*scale)
    # A narrow mandatory transition band, with wider region for uncertain
    # scores. Disagreement is separate from crop coverage.
    geometry=np.where(dist<=max(1.5,2*scale),1.,0.).astype(np.float32)
    sem=(1-np.abs(2*p-1))*(dist<=radius)
    disagree=np.where(covered,np.abs(g-local),0)
    disagree=np.maximum(disagree,conflict.astype(np.float32)*.8)
    # Retain differences even when fusion rejected a local correction;
    # restrict them to the bounded neighborhood of the selected region.
    disagree*=dist<=max(12,round(max(size)*.04))
    changed=(g>.5)!=mask
    disagree=np.maximum(disagree,changed.astype(np.float32)*.8)
    u=np.maximum.reduce([geometry,sem,disagree]).astype(np.float32)
    return mask,p,u,dist,disagree


def _guide(image,binary,probability,evidence):
    guide=image.copy();guide.thumbnail((1920,1920),Image.Resampling.LANCZOS)
    size=guide.size
    mask,p,u,dist,disagree=_semantic(binary,probability,evidence,size)
    # These are reference samples only, not final locked labels.
    fg=mask&(u<.45)&(dist>2)
    bg=~mask&(u<.45)&(dist>2)
    if fg.any() and bg.any():
        rgb=np.asarray(guide.convert('RGB'),np.float32)/255
        affinity,mixed,texture=affinities(rgb,fg,bg)
        close=dist<=max(4,round(max(size)*.008))
        appearance=mixed&(ndi.maximum_filter(texture,size=5)>.018)&close
        domain=(u>=.35)|appearance
        # Bound sparse graph size by processing only active guide pixels.
        # For extremely broad ambiguity, retain the semantic uncertainty
        # instead of building an unbounded graph.
        nodes=int(domain.sum());used=False
        if 0<nodes<=400000:
            f,b=competing_costs(domain,fg&~domain,bg&~domain,rgb,affinity)
            both=np.isfinite(f)&np.isfinite(b)
            ambiguity=np.zeros(mask.shape,np.float32)
            ambiguity[both]=1-np.abs(f[both]-b[both])/np.maximum(f[both]+b[both],1)
            u=np.maximum(u,np.where(domain,ambiguity*.8,0))
            used=True
        u=np.maximum(u,appearance.astype(np.float32)*.7)
    else:nodes=0;used=False
    return guide,mask,u,disagree,dict(guide_nodes=nodes,guide_geodesic=used)


def _native(image,binary,u,disagree,check_active,protected_label=None):
    """Analyze overlapping native windows, accumulating evidence before classification."""
    w,h=image.size
    native_mask=resize(binary,(w,h),True)
    uncertainty=resize(u,(w,h)).copy()
    edge=ndi.maximum_filter(native_mask,size=3)!=ndi.minimum_filter(native_mask,size=3)
    uncertainty[edge]=1.
    support=np.zeros((h,w),bool)
    # Explicit exclusions and instance picks are hard selection constraints,
    # not a separate trimap algorithm. In positive polarity, prevent any
    # expansion outside the selected mask. In complement polarity, prevent
    # erosion of the excluded mask before the alpha is inverted.
    if protected_label==0:
        uncertainty[~native_mask]=0.
        return native_mask,uncertainty,support,dict(windows=0,radius=0)
    if protected_label==255:
        uncertainty[native_mask]=0.
    disputed=resize(disagree,(w,h))
    # Provisional reference anchors; later classification may release them.
    fg=native_mask&(uncertainty<.35)
    boundary=(uncertainty>=.45)|edge
    radius=int(np.clip(round(max(w,h)*.022),12,160))
    cell=512;halo=radius+24
    rows=np.arange(0,h,cell);cols=np.arange(0,w,cell)
    occupied=np.add.reduceat(np.add.reduceat(boundary,rows,axis=0,dtype=np.int32),cols,axis=1,dtype=np.int32)>0
    occupied=ndi.binary_dilation(occupied,structure=np.ones((3,3),bool))
    windows=0
    for iy,ix in zip(*np.nonzero(occupied)):
        check_active()
        x,y=int(cols[ix]),int(rows[iy]);r,b=min(w,x+cell),min(h,y+cell)
        l,t=max(0,x-halo),max(0,y-halo);rr,bb=min(w,r+halo),min(h,b+halo)
        box=np.s_[t:bb,l:rr];core=np.s_[y-t:b-t,x-l:r-l]
        if not boundary[box].any() or not fg[box].any():continue
        near=(ndi.distance_transform_edt(~boundary[box])<=radius)&~native_mask[box]
        cy,cx=np.nonzero(near[core])
        if not len(cx):continue
        x+=int(cx.min());y+=int(cy.min())
        r=l+core[1].start+int(cx.max())+1;b=t+core[0].start+int(cy.max())+1
        l,t=max(0,x-halo),max(0,y-halo);rr,bb=min(w,r+halo),min(h,b+halo)
        box=np.s_[t:bb,l:rr];core=np.s_[y-t:b-t,x-l:r-l]
        anchor=boundary[box];seed=fg[box]
        if not seed.any() or not anchor.any():continue
        near=(ndi.distance_transform_edt(~anchor)<=radius)&~native_mask[box]
        rgb=np.asarray(image.crop((l,t,rr,bb)).convert('RGB'),np.float32)/255
        ridge=ridges(rgb)
        good,affinity=ridge_affinity(rgb,seed)
        strong=near&good&((ridge>.012)|((disputed[box]>.45)&(ridge>.007)))
        weak=near&good&(ridge>.005)
        path=strong|(ndi.binary_dilation(strong)&weak)
        # Geodesic reachability through image-supported ridges; weak or
        # disconnected structures cannot expand the candidate band alone.
        connected=ndi.binary_propagation(anchor,mask=anchor|path,structure=np.ones((3,3),bool))&path
        if not connected.any():continue
        release=ndi.binary_dilation(connected,iterations=2)&near
        # Merge evidence, not labels. Final classification occurs once below.
        ucore=uncertainty[y:b,x:r]
        np.maximum(ucore,release[core].astype(np.float32)*.8,out=ucore)
        support[y:b,x:r]|=connected[core]
        windows+=1
    return native_mask,uncertainty,support,dict(windows=windows,radius=radius)


def generate(image,binary,probability=None,evidence=None,*,protected_label=None,check_active=lambda:None):
    if protected_label not in (None,0,255):
        raise ValueError('Invalid protected selection label')
    binary=np.asarray(binary,bool)
    if binary.ndim!=2 or not binary.size:
        raise ValueError('Invalid binary mask')
    if probability is not None and np.asarray(probability).shape!=binary.shape:
        raise ValueError('Invalid SAM probability dimensions')
    if evidence is not None and any(np.asarray(a).shape!=binary.shape for a in
            (evidence.global_probability,evidence.local_probability,evidence.coverage,evidence.conflict)):
        raise ValueError('Invalid semantic evidence dimensions')
    check_active()
    w,h=image.size
    if not binary.any() or binary.all():
        tri=resize(binary,(w,h),True).astype(np.uint8)*255
        return tri,np.zeros((h,w),bool),{'unknown':0,'support':0}
    _,mask,u,disagree,stats=_guide(image,binary,probability,evidence)
    check_active()
    native_mask,uncertainty,support,native_stats=_native(image,binary,u,disagree,check_active,protected_label)
    check_active()
    tri=classify(native_mask,uncertainty)
    if protected_label==0:tri[~native_mask]=0
    elif protected_label==255:tri[native_mask]=255
    support&=tri==128
    stats.update(native_stats,unknown=int(np.count_nonzero(tri==128)),support=int(support.sum()),disagreement=int((disagree>=.45).sum()))
    return tri,support,stats
