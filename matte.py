"""Optional trimap-guided local alpha refinement."""
import time
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def make_trimap(binary, size, probability=None, image=None, hair_region=None, protect_core=None):
    """Object-relative conservative trimap with image-supported fine detail.
    Work at guide scale; labels remain semantic anchors, not opacity targets.
    """
    w,h=size
    mask=np.asarray(Image.fromarray(np.asarray(binary,dtype=np.uint8)*255).resize(size,Image.Resampling.NEAREST))>0
    if not mask.any() or mask.all(): return mask,mask.astype('uint8')*255,{}
    inside=ndi.distance_transform_edt(mask).astype(np.float32)
    outside,nearest=ndi.distance_transform_edt(~mask,return_indices=True)
    outside=outside.astype(np.float32)
    labels,n=ndi.label(mask)
    scale=max(w,h)/2880
    # Connected-object radius, additionally capped by the local medial thickness.
    # Nearby people can touch; local thickness prevents large connected groups
    # from imposing a large band on their narrow details.
    sizes=np.zeros(n+1,np.float32)
    for i,sl in enumerate(ndi.find_objects(labels),1):
        if sl is not None:
            sizes[i]=min(sl[0].stop-sl[0].start,sl[1].stop-sl[1].start)
    local=ndi.maximum_filter(inside,size=max(3,2*round(12*scale)+1))
    local=np.where(mask,local,local[nearest[0],nearest[1]])
    extent=sizes[labels[nearest[0],nearest[1]]]
    cap=np.clip(np.minimum(extent*.035,local*.35),max(2,3*scale),max(3,12*scale))
    minimum=np.minimum(cap,max(1,2*scale))
    prob=None
    if probability is not None:
        prob=np.asarray(probability,dtype=np.float32)
        if prob.shape!=np.asarray(binary).shape or not np.isfinite(prob).all():
            raise ValueError('Invalid SAM mask probability map')
        prob=np.asarray(Image.fromarray(np.clip(prob,0,1)).resize(size,Image.Resampling.BILINEAR))
    if prob is None:
        inner=inside>minimum;outer=outside>minimum
    else:
        inner=(inside>cap)|((inside>minimum)&(prob>=.95))
        outer=(outside>cap)|((outside>minimum)&(prob<=.05))
    released=0; detail_pixels=0; reach_max=0; image_detail=0
    if image is not None and inner.any() and outer.any():
        rgb=np.asarray(image.convert('RGB'),dtype=np.float32)/255
        smooth=ndi.gaussian_filter(rgb,sigma=(1.2,1.2,0))
        # Estimate colors from local reliable seeds, not from all pixels that
        # happen to be inside/outside a semantic selection.
        fi=ndi.distance_transform_edt(~inner,return_distances=False,return_indices=True)
        bi=ndi.distance_transform_edt(~outer,return_distances=False,return_indices=True)
        fg=smooth[fi[0],fi[1]]; bg=smooth[bi[0],bi[1]]
        delta=fg-bg
        contrast=np.sum(delta*delta,axis=2)
        mix=np.clip(np.sum((rgb-bg)*delta,axis=2)/np.maximum(contrast,1e-6),0,1)
        residual=np.sqrt(np.mean((rgb-(bg+mix[:,:,None]*delta))**2,axis=2))
        # Coherent color mixture plus local texture: image-based rather than
        # prompt-only expansion. A color match alone is insufficient.
        texture=np.sqrt(np.mean((rgb-smooth)**2,axis=2))
        textured=ndi.maximum_filter(texture,size=5)>.022
        coherent=(contrast>.035)&(residual<.065)&textured
        close=np.maximum(inside,outside)<=np.maximum(cap,6*scale)
        candidate=coherent&close&(((~mask)&(mix>.22))|(mask&(mix<.78)))
        inner[candidate]=False;outer[candidate]=False
        image_detail=int(candidate.sum())
        if hair_region is not None and np.any(hair_region):
            detail=np.asarray(Image.fromarray(np.asarray(hair_region,dtype=np.uint8)*255).resize(size,Image.Resampling.NEAREST))>0
            detail &= mask
            dl,dn=ndi.label(detail)
            for i,sl in enumerate(ndi.find_objects(dl),1):
                if sl is None:continue
                length=min(sl[0].stop-sl[0].start,sl[1].stop-sl[1].start)
                if length<3:continue
                # A small head gets a small band. A close-up can earn a
                # larger one, but never a blanket 100-pixel dilation.
                reach=max(3,round(min(38*scale,length*.12)))
                reach_max=max(reach_max,reach)
                ys=slice(max(0,sl[0].start-reach),min(h,sl[0].stop+reach))
                xs=slice(max(0,sl[1].start-reach),min(w,sl[1].stop+reach))
                box=(ys,xs);component=dl[box]==i
                near=ndi.distance_transform_edt(~component)<=reach
                # Require image evidence of foreground in the outer band;
                # background-like gaps require contrast against local hair.
                # Confident opaque non-detail regions cannot be unlocked.
                col=coherent[box]
                dist_in=inside[box];dist_out=outside[box]
                exterior=near&(~mask[box])&(dist_out<=reach)&col&(mix[box]>.23)
                gap=component&(dist_in<=max(reach,length*.22))&(contrast[box]>.045)&(residual[box]<.065)&(mix[box]<.32)
                if prob is not None:
                    gap |= component&(dist_in<=reach)&col&(mix[box]<.55)&(prob[box]<.85)
                # Only immediate neighbors of a supported candidate are freed,
                # preserving the foreground/background anchors elsewhere.
                exterior=ndi.binary_dilation(exterior,iterations=1)&near&(~mask[box])&(dist_out<=reach)
                gap=ndi.binary_dilation(gap,iterations=1)&component&(dist_in<=max(reach,length*.22))
                released+=int(np.count_nonzero(inner[box]&gap))
                detail_pixels+=int(np.count_nonzero(outer[box]&exterior))
                inner[box][gap]=False;outer[box][exterior]=False
    for i,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        component=labels[sl]==i
        if not np.any(inner[sl]&component):
            peak=inside[sl][component].max()
            inner[sl]|=component&(inside[sl]>=max(1,peak*.8))
    protected_count=0
    if protect_core is not None:
        core=np.asarray(Image.fromarray(np.asarray(protect_core,dtype=np.uint8)*255).resize(size,Image.Resampling.NEAREST))>0
        core &= mask;protected_count=int(core.sum());inner[core]=True;outer[core]=False
    trimap=np.full((h,w),128,np.uint8);trimap[inner]=255;trimap[outer]=0
    stats={'min_radius':float(minimum.min()),'max_radius':float(cap.max()),'detail_reach':reach_max,
           'unknown':int(np.count_nonzero(trimap==128)),'image_detail_candidates':image_detail,
           'interior_seeds_released':released,'exterior_detail_released':detail_pixels,'protected_subject_core':protected_count}
    return mask,trimap,stats

def constrain_alpha(alpha,trimap,binary):
    """Reject unsupported low-amplitude halos outside the semantic boundary.
    Hard labels are immutable; stronger changes in image-supported unknown
    areas remain possible. No global feathering or sharpening.
    """
    out=np.array(alpha,dtype=np.uint8,copy=True)
    m=np.asarray(Image.fromarray(np.asarray(binary,dtype=np.uint8)*255).resize((out.shape[1],out.shape[0]),Image.Resampling.NEAREST))>0
    unknown=trimap==128
    # A small continuous dead-zone removes weak spill without clipping real
    # high-opacity recovered structures. Preserve partial alpha elsewhere.
    ext=unknown&~m; interior=unknown&m
    v=out[ext].astype(np.float32)
    out[ext]=np.rint(np.clip((v-12)*255/243,0,255)).astype(np.uint8)
    v=out[interior].astype(np.float32)
    out[interior]=np.rint(255-np.clip((243-v)*255/243,0,255)).astype(np.uint8)
    out[trimap==0]=0;out[trimap==255]=255
    return out

class MatteRefiner:
    def __init__(self, report=print):
        import torch
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor
        self.torch=torch
        self.report=report
        self.processor=VitMatteImageProcessor.from_pretrained('hustvl/vitmatte-base-composition-1k')
        self.model=VitMatteForImageMatting.from_pretrained('hustvl/vitmatte-base-composition-1k').eval()
        self.device='mps' if torch.backends.mps.is_available() else 'cpu'
        self.model.to(self.device)
    def refine(self, image, binary, probability=None, debug_dir=None, hair_region=None, protect_core=None):
        image=image.convert('RGB'); w,h=image.size
        mask,trimap,stats=make_trimap(binary,(w,h),probability,image=image,hair_region=hair_region,protect_core=protect_core)
        if debug_dir is not None:
            Image.fromarray(trimap).save(debug_dir/'last-trimap.png')
        self.report(f'Trimap {"confidence-adaptive" if probability is not None else "fixed"}: {stats}')
        inner=trimap==255; outer=trimap==0; unknown=trimap==128
        if not unknown.any(): return Image.fromarray(trimap)
        ys,xs=np.nonzero(unknown); pad=64
        x0=max(0,int(xs.min())-pad); x1=min(w,int(xs.max())+pad+1)
        y0=max(0,int(ys.min())-pad); y1=min(h,int(ys.max())+pad+1)
        box=(x0,y0,x1,y1); crop=image.crop(box); tri=Image.fromarray(trimap[y0:y1,x0:x1])
        # Limit attention memory; crop around uncertain boundary before resizing.
        scale=min(1,1280/max(crop.size))
        if scale<1:
            size=tuple(max(1,round(v*scale)) for v in crop.size)
            crop=crop.resize(size,Image.Resampling.LANCZOS); tri=tri.resize(size,Image.Resampling.NEAREST)
        inputs=self.processor(images=crop,trimaps=tri,return_tensors='pt')
        def infer():
            with self.torch.inference_mode():
                return self.model(**{k:v.to(self.device) for k,v in inputs.items()}).alphas[0,0].detach().cpu().numpy()
        t=time.perf_counter()
        try: a=infer()
        except (RuntimeError,NotImplementedError) as e:
            if self.device!='mps': raise
            self.report('ViTMatte GPU fallback to CPU: '+str(e)[:160])
            self.device='cpu'; self.model.to('cpu'); self.torch.mps.empty_cache(); a=infer()
        a=a[:crop.height,:crop.width]
        if not np.isfinite(a).all(): raise RuntimeError('Non-finite alpha from ViTMatte')
        a=np.asarray(Image.fromarray(np.clip(a*255,0,255).astype('uint8')).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR))
        out=mask.astype('uint8')*255
        out[y0:y1,x0:x1]=a
        out[inner]=255; out[outer]=0
        out=constrain_alpha(out,trimap,binary)
        self.report(f'ViTMatte Base {self.device}: {time.perf_counter()-t:.2f}s, crop {crop.size}, soft pixels {np.count_nonzero((out>0)&(out<255))}')
        return Image.fromarray(out)
