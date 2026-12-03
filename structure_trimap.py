"""Category-independent, native-resolution uncertainty recovery.

Only hard background labels supported by connected image evidence are released.
No new foreground labels are created. Process bounded windows with a context halo
rather than allocating full-image floating-point derivative tensors.
"""
import numpy as np
from scipy import ndimage as ndi
from PIL import Image


def ridge_evidence(rgb):
    gray=rgb @ np.array([.299,.587,.114],np.float32)
    strength=np.zeros(gray.shape,np.float32)
    for sigma in (1.,2.,3.5):
        xx=ndi.gaussian_filter(gray,sigma,order=(0,2))*sigma**2
        yy=ndi.gaussian_filter(gray,sigma,order=(2,0))*sigma**2
        xy=ndi.gaussian_filter(gray,sigma,order=(1,1))*sigma**2
        mid=(xx+yy)*.5
        rad=np.sqrt(((xx-yy)*.5)**2+xy**2)
        a,b=np.abs(mid+rad),np.abs(mid-rad)
        high,low=np.maximum(a,b),np.minimum(a,b)
        # Strong curvature across the line, weak curvature along it.
        strength=np.maximum(strength,np.maximum(high-1.5*low,0))
    return strength


def expand_structure(image, trimap, binary, prior=None, *, check_active=lambda:None):
    """Release evidence-supported background; return trimap, support and counts.

    The mask is only a semantic anchor. Both light and dark ridges can qualify.
    A connected path and local foreground affinity are required, with a finite
    search distance. The optional pre-local mask supplies disputed pixels but
    cannot itself extend the search or force a foreground label.
    """
    w,h=image.size
    if trimap.shape!=(h,w):raise ValueError('Invalid native trimap dimensions')
    tri=np.array(trimap,copy=True)
    support=np.zeros((h,w),bool)
    unknown=trimap==128
    if not unknown.any() or not np.any(trimap==255):
        return tri,support,{'released':0,'disputed':0,'windows':0}
    radius=int(np.clip(round(max(w,h)*.022),12,160))
    cell=512;halo=radius+24
    rows=np.arange(0,h,cell);cols=np.arange(0,w,cell)
    occupied=np.add.reduceat(np.add.reduceat(unknown,rows,axis=0,dtype=np.int32),cols,axis=1,dtype=np.int32)>0
    occupied=ndi.binary_dilation(occupied,structure=np.ones((3,3),bool))
    prior_native=None
    if prior is not None:
        a=np.asarray(prior,bool);b=np.asarray(binary,bool)
        if a.shape!=b.shape:raise ValueError('Invalid global prior shape')
        disagreement=a&~b
        if disagreement.any():
            prior_native=np.asarray(Image.fromarray(disagreement).resize((w,h),Image.Resampling.NEAREST))
    stats={'released':0,'disputed':0,'windows':0,'radius':radius}
    for iy,ix in zip(*np.nonzero(occupied)):
        check_active()
        x,y=int(cols[ix]),int(rows[iy]);r,b=min(w,x+cell),min(h,y+cell)
        l,t=max(0,x-halo),max(0,y-halo);rr,bb=min(w,r+halo),min(h,b+halo)
        box=np.s_[t:bb,l:rr];core=np.s_[y-t:b-t,x-l:r-l]
        base=trimap[box];seed=base==255;uncertain=base==128
        if not seed.any() or not uncertain.any():continue
        distance=ndi.distance_transform_edt(~uncertain)
        near=(distance<=radius)&(base==0)
        cy,cx=np.nonzero(near[core])
        if not len(cx):continue
        # Crop to the actually active part of the cell, preserving a halo
        # large enough to trace a candidate back to the original unknown band.
        x+=int(cx.min());y+=int(cy.min())
        r=l+core[1].start+int(cx.max())+1
        b=t+core[0].start+int(cy.max())+1
        l,t=max(0,x-halo),max(0,y-halo);rr,bb=min(w,r+halo),min(h,b+halo)
        box=np.s_[t:bb,l:rr];core=np.s_[y-t:b-t,x-l:r-l]
        base=trimap[box];seed=base==255;uncertain=base==128
        if not seed.any() or not uncertain.any():continue
        distance=ndi.distance_transform_edt(~uncertain)
        near=(distance<=radius)&(base==0)
        rgb=np.asarray(image.crop((l,t,rr,bb)).convert('RGB'),np.float32)/255
        ridge=ridge_evidence(rgb)
        # Local background estimate at a scale wider than the ridge. Nearest
        # reliable foreground supplies the direction of plausible color mixing.
        bg=ndi.gaussian_filter(rgb,(7,7,0))
        smooth=ndi.gaussian_filter(rgb,(1.2,1.2,0))
        idx=ndi.distance_transform_edt(~seed,return_distances=False,return_indices=True)
        fg=smooth[idx[0],idx[1]]
        delta=fg-bg
        contrast=np.sum(delta**2,axis=2)
        residual=rgb-bg
        mix=np.sum(residual*delta,axis=2)/np.maximum(contrast,1e-6)
        error=np.sum((residual-np.clip(mix,0,1)[...,None]*delta)**2,axis=2)
        original_error=np.sum(residual**2,axis=2)
        affinity=(contrast>.008)&(mix>.025)&(error<.75*original_error)
        # Lower evidence threshold only where a local crop removed global
        # foreground. Even there, require connected directional detail.
        disputed=prior_native[box] if prior_native is not None else np.zeros_like(seed)
        strong=near&affinity&((ridge>.012)|(disputed&(ridge>.007)))
        weak=near&affinity&(ridge>.005)
        # Allow tiny interruptions in subpixel ridges but not broad expansion.
        path=ndi.binary_dilation(strong,iterations=1)&(weak|strong)
        path|=strong
        connected=ndi.binary_propagation(uncertain,mask=uncertain|path,structure=np.ones((3,3),bool))&path
        if not connected.any():continue
        # Give the matting model context immediately surrounding the candidate.
        release=ndi.binary_dilation(connected,iterations=2)&near
        c=release[core];s=connected[core]
        tri[y:b,x:r][c]=128
        support[y:b,x:r]|=s
        stats['released']+=int(c.sum())
        stats['disputed']+=int((c&disputed[core]).sum())
        stats['windows']+=1
    return tri,support,stats
