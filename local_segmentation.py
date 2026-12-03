"""Bounded, category-independent, global-to-local SAM segmentation.

All coordinates are on the global mask grid. Crops are taken from the higher
resolution oriented source; their predictions are mapped back onto that grid.
No new concepts are inferred and only detections anchored to the original
selection are eligible for fusion.
"""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Crop:
    box: tuple[int, int, int, int]
    scale: float


def _starts(length, size, step):
    if size >= length:
        return [0]
    return sorted(set(range(0, length-size+1, step)) | {length-size})


def plan_crops(mask, probability, budget=6):
    """Select overlapping contextual and finer crops by boundary evidence.

    The broad scale covers long boundaries first; the second scale prioritizes
    ambiguous scores and remaining boundary coverage. Budget is a hard limit.
    """
    mask=np.asarray(mask,dtype=bool)
    probability=np.asarray(probability,dtype=np.float32)
    if probability.shape != mask.shape or not np.isfinite(probability).all():
        raise ValueError('Invalid global segmentation confidence')
    h,w=mask.shape
    if budget <= 0 or not mask.any() or mask.all() or max(h,w)<512:
        return []
    boundary=ndi.binary_dilation(mask)^ndi.binary_erosion(mask,border_value=1)
    radius=max(3,round(.035*max(h,w)))
    near=ndi.distance_transform_edt(~boundary)<=radius
    uncertainty=1-np.abs(2*np.clip(probability,0,1)-1)
    evidence=(near*(.35+.65*uncertainty)+boundary*.8).astype(np.float32)
    # Integral-image scoring makes crop ranking deterministic.
    remaining=evidence.copy()
    result=[]
    scales=(.55,.33)
    for scale,limit in zip(scales,((budget+1)//2,budget//2)):
        side=max(256,round(max(h,w)*scale))
        cw,ch=min(w,side),min(h,side)
        if cw==w and ch==h:
            continue
        margin=max(1,round(min(cw,ch)*.13))
        step=max(1,round(side*.28))
        boxes=[(x,y,x+cw,y+ch) for y in _starts(h,ch,step) for x in _starts(w,cw,step)]
        def core(box):
            x,y,r,b=box
            return x+(margin if x else 0),y+(margin if y else 0),r-(margin if r<w else 0),b-(margin if b<h else 0)
        cores=[core(b) for b in boxes]
        # Revisit the strongest boundary at the finer scale as well as filling
        # remaining holes in coverage; avoid repeatedly spending the same scale.
        priority=remaining.copy() if scale==scales[0] else .55*remaining+.45*evidence
        for _ in range(limit):
            integral=np.pad(priority,((1,0),(1,0))).cumsum(0,dtype=np.float64).cumsum(1)
            scores=np.array([integral[b,r]-integral[y,r]-integral[b,x]+integral[y,x] for x,y,r,b in cores])
            i=int(np.argmax(scores))
            if scores[i]<=0: break
            box=boxes[i]
            x,y,r,b=cores[i]
            patch=mask[box[1]:box[3],box[0]:box[2]]
            if patch.any() and not patch.all():
                result.append(Crop(box,scale))
                remaining[y:b,x:r]*=.25
            priority[y:b,x:r]=0
            # Suppress exact repeats even if another candidate covers the same core.
            cores[i]=(0,0,0,0)
    return result[:budget]


def source_crop(source, box, grid_size, max_side=1280):
    """Map an integer mask-grid box to its oriented source pixels."""
    w,h=grid_size
    sw,sh=source.size
    x,y,r,b=box
    crop=source.crop((round(x*sw/w),round(y*sh/h),round(r*sw/w),round(b*sh/h)))
    crop.thumbnail((max_side,max_side),Image.Resampling.LANCZOS)
    return crop


def _resize_probability(probability, size):
    return np.asarray(Image.fromarray(np.asarray(probability,dtype=np.float32)).resize(size,Image.Resampling.BILINEAR))


def anchored_prediction(predictions, anchor, size):
    """Merge only local instances with meaningful overlap with global anchors.

    A local instance cannot introduce an unrelated object with no overlap.
    An absent/unmatched result is not evidence for removing global pixels.
    """
    merged=None
    weight=0.
    for probability,score in predictions:
        if not np.isfinite(score) or score<.5: continue
        probability=_resize_probability(probability,size)
        if not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:
            raise ValueError('Invalid local segmentation confidence')
        binary=probability>.5
        overlap=np.count_nonzero(binary&anchor)
        if overlap<max(8,.20*min(np.count_nonzero(binary),np.count_nonzero(anchor))):
            continue
        if overlap<.15*np.count_nonzero(binary):
            continue
        merged=probability.copy() if merged is None else np.maximum(merged,probability)
        weight=max(weight,float(score))
    return merged,weight


def _window(box,shape):
    h,w=shape;x,y,r,b=box
    def ramp(n,first,last):
        a=np.ones(n,np.float32);k=max(1,round(n*.14))
        v=np.linspace(0,1,k,dtype=np.float32)
        if not first:a[:k]=v
        if not last:a[-k:]=v[::-1]
        return a
    return ramp(b-y,y==0,b==h)[:,None]*ramp(r-x,x==0,r==w)[None,:]


def refine_local(source, mask, probability, infer, *, budget=6, progressive=True, check_active=lambda:None, progress=lambda _:None, evidence=None):
    """Refine one concept with local SAM predictions, using conservative fusion.

    'infer' takes one cropped RGB image and returns (pixel membership, instance
    score) pairs for the exact same concept. The original global result is the
    prior. Strong local predictions near the global boundary can correct it;
    a strongly contradictory global label requires corroboration by two crops.
    """
    mask=np.asarray(mask,dtype=bool)
    probability=np.asarray(probability,dtype=np.float32)
    crops=plan_crops(mask,probability,budget)
    stats={'planned':len(crops),'executed':0,'accepted':0,'added':0,'removed':0,'stop':'budget'}
    if not crops:
        stats['stop']='no-crops'
        if evidence is not None:
            evidence.update(probability=probability.copy(),coverage=np.zeros_like(mask),conflict=np.zeros_like(mask))
        return mask,probability,stats
    if progressive:
        # Sample both scales early. Retain the planner's priority within each.
        broad=[c for c in crops if c.scale>=.5]
        fine=[c for c in crops if c.scale<.5]
        crops=[c for i in range(max(len(broad),len(fine))) for group in (broad,fine) for c in group[i:i+1]]
    h,w=mask.shape
    distance=np.where(mask,ndi.distance_transform_edt(mask),ndi.distance_transform_edt(~mask))
    corridor=distance<=max(8,round(.085*max(h,w)))
    total=np.zeros(mask.shape,np.float32)
    weights=np.zeros_like(total)
    positive=np.zeros(mask.shape,np.uint8)
    negative=np.zeros_like(positive)
    # Risk is category independent: narrow global boundary band plus score
    # uncertainty. Only count risk reachable by the planned trusted cores.
    # Do not mistake a small change to a very large mask for convergence.
    if progressive and len(crops)>2:
        risk=corridor.astype(np.float32)
        risk*=.35+.65*(1-np.abs(2*probability-1))
        risk*=np.where(distance<=max(3,round(.035*max(h,w))),1.,.25)
        planned=np.zeros(mask.shape,bool)
        for crop in crops:
            x,y,r,b=crop.box
            planned[y:b,x:r]|=_window(crop.box,mask.shape)>=.55
        risk*=planned
        risk_total=float(risk.sum())
        attempted=np.zeros(mask.shape,bool)
        accepted=np.zeros(mask.shape,bool)
        conflict=np.zeros(mask.shape,bool)
        scales=set()
    else:
        risk_total=0.
    for i,crop in enumerate(crops,1):
        check_active()
        progress(f'Local SAM crop {i}/{len(crops)}')
        x,y,r,b=crop.box;sl=np.s_[y:b,x:r]
        local,score=anchored_prediction(infer(source_crop(source,crop.box,(w,h))),mask[sl],(r-x,b-y))
        check_active()
        stats['executed']+=1
        win=_window(crop.box,mask.shape)
        if risk_total:
            scales.add(crop.scale)
            attempted[sl]|=win>=.55
        if local is None:
            # Failed crops alone cannot establish convergence. Only skip
            # redundant attempts once both scales sampled almost all risk.
            if risk_total and i>=2 and i<len(crops) and len(scales)>=2 and not stats['accepted'] and float(risk[attempted].sum())>=.95*risk_total:
                stats['stop']='redundant-unmatched'
                break
            continue
        stats['accepted']+=1
        wt=win*score*(1.7 if crop.scale<.5 else 1.)
        # A missed instance inside a crop is not negative evidence. Only
        # reconsider components that the crop actually rediscovered.
        labels,n=ndi.label(mask[sl])
        if n:
            sizes=np.bincount(labels.ravel())
            hits=np.bincount(labels[local>.5],minlength=n+1)
            matched=(hits>=np.maximum(3,.20*sizes))
            matched[0]=True
            wt*=matched[labels]
        total[sl]+=local*wt;weights[sl]+=wt
        trusted=(win>=.55)&(wt>0)
        positive[sl]+=trusted&(local>=.55)
        negative[sl]+=trusted&(local<=.45)
        if risk_total:
            accepted[sl]|=trusted
            conflict[sl]|=trusted&(((local>=.55)&~mask[sl])|((local<=.45)&mask[sl]))
            # Require accepted evidence from both scales, broad coverage and
            # negligible disagreement. Any meaningful correction earns the
            # full budget for further investigation, even if it is rejected
            # by the final confidence gate.
            if i>=2 and i<len(crops) and len(scales)>=2 and stats['accepted']==i:
                coverage=float(risk[accepted].sum())/risk_total
                disagreement=float(risk[conflict].sum())/risk_total
                if coverage>=.95 and disagreement<=.005:
                    stats['stop']='converged'
                    break
    local=np.divide(total,weights,out=np.zeros_like(total),where=weights>0)
    valid=corridor&(weights>=.35)
    if evidence is not None:
        evidence.update(probability=local,coverage=valid,
                        conflict=valid&(((positive>0)&(negative>0))|
                                        ((local>=.55)&~mask)|((local<=.45)&mask)))
    # A local miss can be crop-context failure. Strongly confident global
    # interiors/exteriors need independent corroboration before being changed.
    add=valid&~mask&(local>=.55)&((probability>=.15)|(positive>=2))
    remove=valid&mask&(local<=.45)&((probability<=.85)|(negative>=2))
    result=mask.copy();result[add]=True;result[remove]=False
    labels,n=ndi.label(mask)
    if n:
        sizes=np.bincount(labels.ravel())
        kept=np.bincount(labels[mask&result],minlength=n+1)
        restore=(kept<np.maximum(1,.20*sizes))
        restore[0]=False
        remove &= ~restore[labels]
        result[mask&~remove]=True
    fused=probability.copy()
    agree=valid&((local>.5)==mask)
    fused[agree]=.5*probability[agree]+.5*local[agree]
    fused[add]=np.maximum(.51,local[add])
    fused[remove]=np.minimum(.49,local[remove])
    stats['added']=int(add.sum());stats['removed']=int(remove.sum())
    return result,fused,stats
