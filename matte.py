"""Optional trimap-guided local alpha refinement."""
import time
import numpy as np
from PIL import Image
from trimap import generate
from trimap.constraints import constrain_alpha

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
    def refine(self, image, binary, probability=None, debug_dir=None, *, evidence=None, protected_label=None, check_active=lambda:None):
        image=image.convert('RGB'); w,h=image.size
        trimap,support,stats=generate(image,binary,probability,evidence,protected_label=protected_label,check_active=check_active)
        if debug_dir is not None:
            Image.fromarray(trimap).save(debug_dir/'last-trimap.png')
            Image.fromarray(support.astype(np.uint8)*255).save(debug_dir/'last-structure-support.png')
        self.report(f'Evidence-driven trimap: {stats}')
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
        out=np.asarray(Image.fromarray(np.asarray(binary,bool)).resize((w,h),Image.Resampling.NEAREST)).astype('uint8')*255
        out[y0:y1,x0:x1]=a
        out[inner]=255; out[outer]=0
        out=constrain_alpha(out,trimap,binary,structure_support=support)
        self.report(f'ViTMatte Base {self.device}: {time.perf_counter()-t:.2f}s, crop {crop.size}, soft pixels {np.count_nonzero((out>0)&(out<255))}')
        return Image.fromarray(out)
