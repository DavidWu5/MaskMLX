"""Native-resolution patch matting using a globally constructed trimap."""
import time
import numpy as np
from PIL import Image
from matte import make_trimap,constrain_alpha
from tile_planner import plan_adaptive

def starts(length,tile,stride):
    if length<=tile: return [0]
    return sorted(set(list(range(0,length-tile+1,stride))+[length-tile]))

def plan_tiles(trimap,tile=1024,overlap=256):
    h,w=trimap.shape
    for y in starts(h,tile,tile-overlap):
        for x in starts(w,tile,tile-overlap):
            box=(x,y,min(x+tile,w),min(y+tile,h))
            if np.any(trimap[y:box[3],x:box[2]]==128): yield box

def weight(n,overlap,first,last):
    v=np.ones(n,np.float32); ramp=min(overlap,n//2)
    if ramp:
        r=(.5-.5*np.cos(np.pi*(np.arange(ramp,dtype=np.float32)+.5)/ramp))
        if not first: v[:ramp]=r
        if not last: v[-ramp:]=r[::-1]
    return v

class TiledMatte:
    def __init__(self,report=print):
        import os
        self.report=report
        self.native=None
        self.reference=None
        self.mode=os.environ.get('MASKMLX_MATTE_BACKEND','mlx16')
        if self.mode not in ('mlx16','mlx32','mps'): raise ValueError('Invalid MASKMLX_MATTE_BACKEND')
        if self.mode!='mps':
            try:
                import mlx.core as mx
                from vitmatte_mlx import ViTMatteMLX
                self.native=ViTMatteMLX(mx.float16 if self.mode=='mlx16' else mx.float32)
                self.device=self.mode
                self.report('ViTMatte Small native '+self.mode)
            except Exception as e:
                self.report('Native ViTMatte unavailable; using reference: '+str(e))
        if self.native is None: self.load_reference()
    def load_reference(self):
        import torch
        from transformers import VitMatteForImageMatting,VitMatteImageProcessor
        self.torch=torch
        model='hustvl/vitmatte-small-composition-1k'
        self.processor=VitMatteImageProcessor.from_pretrained(model)
        self.model=VitMatteForImageMatting.from_pretrained(model).eval()
        self.device='mps' if torch.backends.mps.is_available() else 'cpu'
        self.model.to(self.device)
        self.reference=True
    def predict(self,image,tri):
        if self.native is not None:
            try:
                a=self.native.predict(image,tri)
                if a.shape!=tri.shape or not np.isfinite(a).all(): raise RuntimeError('Invalid MLX alpha')
                return np.clip(a,0,1)
            except Exception as e:
                self.report('Native ViTMatte failed; falling back to PyTorch: '+str(e))
                self.native=None
                import mlx.core as mx
                mx.clear_cache()
                self.load_reference()
        inputs=self.processor(images=image,trimaps=Image.fromarray(tri),return_tensors='pt')
        def infer():
            with self.torch.inference_mode():
                return self.model(**{k:v.to(self.device) for k,v in inputs.items()}).alphas[0,0].detach().float().cpu().numpy()[:image.height,:image.width]
        try: a=infer()
        except (RuntimeError,NotImplementedError):
            if self.device!='mps': raise
            self.report('Tiled ViTMatte: GPU fallback to CPU')
            self.device='cpu'; self.model.to('cpu'); self.torch.mps.empty_cache(); a=infer()
        if not np.isfinite(a).all(): raise RuntimeError('Invalid tile alpha')
        return np.clip(a,0,1)
    def refine(self,image,binary,probability=None,debug_dir=None,progress=lambda _:None,prior=None,structure=True,check_active=lambda:None):
        w,h=image.size
        # Global semantic trimap at native Adobe mask scale, then native RAW
        # pixels for each patch. Avoid full-resolution distance-transform RAM.
        guide=image.copy(); guide.thumbnail((2880,2880),Image.Resampling.LANCZOS)
        _,tri,stats=make_trimap(binary,guide.size,probability,image=guide)
        tri=np.asarray(Image.fromarray(tri).resize((w,h),Image.Resampling.NEAREST))
        support=None
        if structure:
            from structure_trimap import expand_structure
            progress('Analyzing fine image structures')
            started=time.perf_counter()
            tri,support,detail=expand_structure(image,tri,binary,prior,check_active=check_active)
            self.report(f'Structure trimap: {detail}; {time.perf_counter()-started:.3f}s')
            if debug_dir is not None:
                Image.fromarray(support.astype(np.uint8)*255).save(debug_dir/'last-structure-support.png')
        elif debug_dir is not None:
            (debug_dir/'last-structure-support.png').unlink(missing_ok=True)
        unknown=tri==128
        if debug_dir is not None: Image.fromarray(tri).save(debug_dir/'last-trimap.png')
        tplan=time.perf_counter()
        tiles,plan_stats=plan_adaptive(tri)
        self.report(f'Tile planner: {plan_stats}; {time.perf_counter()-tplan:.3f}s')
        self.report(f'Tiled trimap {stats}; native {w}x{h}; {len(tiles)} tiles, unknown {np.count_nonzero(unknown)}')
        out=self.render_tiles(image,tri,tiles,progress)
        return Image.fromarray(constrain_alpha(np.asarray(out),tri,binary,structure_support=support))
    def render_tiles(self,image,tri,tiles,progress=lambda _:None):
        w,h=image.size
        unknown=tri==128
        # Accumulate only unknown pixels; keep hard labels immutable.
        total=np.zeros((h,w),np.float32); weights=np.zeros_like(total)
        t=time.perf_counter()
        for i,(x,y,x1,y1) in enumerate(tiles,1):
            progress(f'ViTMatte Small tile {i}/{len(tiles)}')
            patch=tri[y:y1,x:x1]
            a=self.predict(image.crop((x,y,x1,y1)),patch)
            wy=weight(y1-y,256,y==0,y1==h); wx=weight(x1-x,256,x==0,x1==w)
            wt=wy[:,None]*wx[None,:]*(patch==128)
            total[y:y1,x:x1]+=a*wt; weights[y:y1,x:x1]+=wt
        assert np.all(weights[unknown]>0),'Uncovered unknown pixels'
        out=(tri==255).astype(np.uint8)*255
        out[unknown]=np.rint(np.clip(total[unknown]/weights[unknown],0,1)*255).astype(np.uint8)
        self.report(f'Tiled ViTMatte Small {self.device}: {len(tiles)} tiles in {time.perf_counter()-t:.2f}s, soft pixels {np.count_nonzero((out>0)&(out<255))}')
        return Image.fromarray(out)
