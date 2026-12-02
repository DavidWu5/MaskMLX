import os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent; RUN=ROOT/'run'; RUN.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'sam3-src'))
def status(state,message):
    t=RUN/'status.tmp'; t.write_text(state+'\n'+str(message).replace('\n',' ')[:700]); os.replace(t,RUN/'status.txt'); print(state,message,flush=True)
class StopRequested(Exception): pass

def stopping():
    try: return (RUN/'stop-request.txt').read_text().strip()==str(os.getpid())
    except FileNotFoundError: return False

def check_stop():
    if stopping(): raise StopRequested('Model stopped before mask commit')

def tile_progress(message):
    check_stop()
    status('BUSY',message)

def main():
    status('LOADING','Loading SAM 3 MLX (first run downloads weights)')
    import numpy as np, rawpy, mlx.core as mx
    from PIL import Image
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from encoder import apply_demo,read_metadata
    from photo_support import validate,signature,debug_dir,sidecars,is_rendered
    from prompt_ops import parse_prompt, evaluate, combine_probabilities
    m=build_sam3_image_model(); p=Sam3Processor(m,confidence_threshold=0.35)
    cached_path=None; cached_signature=None; cached=None; im=None; highres=None; fullres=None; matte=None; base_matte=None; status('READY','Model ready — local GPU')
    save_helper=None
    while True:
        if stopping():
            if save_helper is not None and save_helper.poll() is None:
                save_helper.terminate()
                try: save_helper.wait(timeout=1)
                except subprocess.TimeoutExpired: save_helper.kill(); save_helper.wait()
            for name in ('job.txt','confirm-request.txt','stop-request.txt'):
                (RUN/name).unlink(missing_ok=True)
            status('OFFLINE','Model stopped')
            # Only remove our own PID file. No metadata writes follow this.
            try:
                if (RUN/'pid').read_text().strip()==str(os.getpid()): (RUN/'pid').unlink()
            except FileNotFoundError: pass
            return
        confirm=RUN/'confirm-request.txt'
        if confirm.exists():
            action=confirm.read_text().strip(); confirm.unlink()
            import subprocess
            try:
                with (RUN/'confirm.log').open('a') as log:
                    if action=='save':
                        if save_helper is not None and save_helper.poll() is None: save_helper.terminate()
                        save_helper=subprocess.Popen(['/usr/bin/osascript',str(ROOT/'confirm-save.applescript')],stdout=log,stderr=log)
                    else:
                        subprocess.run(['/usr/bin/osascript',str(ROOT/'confirm-read.applescript')],stdout=log,stderr=log,timeout=12)
            except Exception as exc: print('Confirmation helper:',exc,flush=True)
        job=RUN/'job.txt'
        if not job.exists(): time.sleep(.2); continue
        if save_helper is not None:
            if save_helper.poll() is None: save_helper.terminate()
            try: save_helper.wait(timeout=1)
            except subprocess.TimeoutExpired: save_helper.kill(); save_helper.wait()
            save_helper=None
        request=job.read_text(); job.unlink(); parts=request.split('\n',6); raw,prompt=parts[:2]; token=parts[2] if len(parts)>2 else ''; quality=parts[3].strip() if len(parts)>3 else 'fast'; mask_name=parts[4] if len(parts)>4 else 'SAM: '+prompt; expected_count=int(parts[5]) if len(parts)>5 else None; temporary_name=parts[6].strip() if len(parts)>6 else None; raw=Path(raw).resolve(); prompt=prompt.strip()
        def complete(kind,message):
            if token:
                t=RUN/'result.tmp'; t.write_text(token+'\n'+kind+'\n'+message); os.replace(t,RUN/'result.txt')
            status('READY',message)
        try:
            check_stop()
            raw=validate(raw); assert 0<len(prompt)<=300,'Enter a short object description'
            from encoder import TEMPLATES
            offline=expected_count==-1 and not token and mask_name=='__MASKMLX_OFFLINE_TEST__'
            assert raw in TEMPLATES or temporary_name or offline,'Image-specific native template required'
            xmp,acr=sidecars(raw)
            raw_sig=signature(raw)
            initial_sidecars=read_metadata(raw)
            if is_rendered(raw) and token:
                import json
                from rendered_metadata import image_hash
                manifest=ROOT/'research'/'transactions'/token/'manifest.json'
                original=json.loads(manifest.read_text())
                assert original['raw']==str(raw) and original['image_data_hash']==image_hash(raw),'Image data changed during Lightroom metadata save' 
            debug=debug_dir(raw)
            plan=parse_prompt(prompt)
            orientation=__import__('re').search(r'tiff:Orientation="(\d+)"',initial_sidecars[1].decode('utf-8')); orientation=int(orientation.group(1)) if orientation else 1
            if is_rendered(raw):
                with Image.open(raw) as image:
                    orientation=int(image.getexif().get(274,orientation))
            key=(raw_sig,orientation)
            if cached_path!=raw or cached_signature!=key:
                status('BUSY','Preparing image and encoding')
                if is_rendered(raw):
                    with Image.open(raw) as image:
                        im=image.convert('RGB')
                    im.thumbnail((2880,2880),Image.Resampling.LANCZOS)
                else:
                    with rawpy.imread(str(raw)) as r:
                        s=r.sizes; im=Image.fromarray(r.postprocess(use_camera_wb=True,user_flip=0,half_size=True))
                        if s.crop_width>0 and s.crop_height>0:
                            sx=im.width/s.width; sy=im.height/s.height
                            box=tuple(round(v) for v in (s.crop_left_margin*sx,s.crop_top_margin*sy,(s.crop_left_margin+s.crop_width)*sx,(s.crop_top_margin+s.crop_height)*sy))
                            if box[2]<=im.width and box[3]<=im.height: im=im.crop(box)
                transforms={6:Image.Transpose.ROTATE_270,8:Image.Transpose.ROTATE_90,3:Image.Transpose.ROTATE_180}; assert orientation in (1,3,6,8),'Unsupported orientation'
                if orientation in transforms: im=im.transpose(transforms[orientation])
                fullres=None; highres=im.copy(); highres.thumbnail((2880,2880)); im.thumbnail((1920,1920)); cached=p.set_image(im); cached_path=raw; cached_signature=key
            probabilities={}
            def detect(term):
                check_stop()
                p.reset_all_prompts(cached)
                result=p.set_text_prompt(term,cached)
                mx.eval(result['masks'],result['scores'])
                scores=np.asarray(result['scores'])
                print('Concept:',term,'instances:',len(scores),flush=True)
                if not len(scores): return None,0
                a=np.asarray(result['masks']).reshape(-1,im.height,im.width)
                if quality in ('hd','base'):
                    # The installed processor calls this mask_logits, but it
                    # already applied sigmoid. Do not sigmoid it again.
                    mx.eval(result['mask_logits'])
                    prob=np.asarray(result['mask_logits'],dtype=np.float32).reshape(-1,im.height,im.width)
                    assert np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1,'Invalid SAM pixel probabilities'
                    probabilities[term]=np.max(prob,axis=0)
                return np.any(a,axis=0),len(scores)
            combined,count,missing=evaluate(plan,detect,lambda msg:status('BUSY',msg))
            import re
            direct_background=len(plan.include)==1 and not plan.exclude and not plan.invert and plan.include[0].casefold() in ('background','photo background','image background')
            # Protect person pixels from a background prediction. Only add
            # body parts attached to a detected person, not arbitrary objects.
            protected=None; ear_core=None; person_core=None; detected_hair=None
            if direct_background and not missing:
                status('BUSY','Checking background for missed people')
                person,_=detect('person')
                if person is not None and person.any():
                    from scipy import ndimage as ndi
                    protected=person.copy()
                    person_core=ndi.distance_transform_edt(person)>4
                    Image.fromarray(person.astype('uint8')*255).save(debug/'last-person.png')
                    if quality in ('hd','base'): protect_prob=probabilities['person'].copy()
                    nearby=ndi.binary_dilation(person,iterations=max(8,round(max(person.shape)*.025)))
                    for part in ('ear','hair'):
                        status('BUSY','Protecting subject '+part)
                        part_mask,_=detect(part)
                        if part_mask is None: continue
                        labels,n=ndi.label(part_mask)
                        for i in range(1,n+1):
                            component=labels==i
                            if not np.any(component&nearby): continue
                            protected |= component
                            if part=='ear':
                                if ear_core is None: ear_core=np.zeros_like(person)
                                ear_core |= ndi.distance_transform_edt(component)>1.5
                            if part=='hair':
                                if detected_hair is None: detected_hair=np.zeros_like(person)
                                detected_hair |= component
                            if quality in ('hd','base'):
                                protect_prob=np.maximum(protect_prob,np.where(component,probabilities[part],0))
                    print('Background subject protection:',int(np.count_nonzero(combined&protected)),'pixels recovered',flush=True)
                    combined &= ~protected
                    if ear_core is not None:
                        print('Ear foreground core:',np.count_nonzero(ear_core),'SAM pixels',flush=True)
                        Image.fromarray(ear_core.astype('uint8')*255).save(debug/'last-ear-core.png')
                    # Remove thin isolated border fragments from a background
                    # complement when they do not touch the detected subject.
                    # Do not remove disconnected non-border foreground objects.
                    fg=~combined; labels,n=ndi.label(fg)
                    border_ids=np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
                    removed=0
                    for k in border_ids:
                        if k==0: continue
                        c=labels==k
                        if np.any(c&nearby): continue
                        if np.count_nonzero(c)<fg.size*.005 and ndi.distance_transform_edt(c).max()<max(6,round(max(fg.shape)*.008)):
                            combined[c]=True; removed+=int(np.count_nonzero(c))
                    if removed: print('Removed isolated border artifacts:',removed,flush=True)
            if missing:
                complete('NONE','No matching objects found for: '+', '.join(missing)+'; no files changed'); continue
            if not np.any(combined):
                complete('NONE','Mask is empty after combining; no files changed'); continue
            status('BUSY','Combining mask regions')
            mask=Image.fromarray(combined.astype('uint8')*255)
            mask.save(debug/'last-mask.png')
            if quality in ('hd','base'):
                if quality=='hd':
                    if matte is None:
                        status('BUSY','Loading tiled ViTMatte Small')
                        from tiled_matte import TiledMatte
                        matte=TiledMatte(report=print)
                    if fullres is None:
                        status('BUSY','Decoding full-resolution image')
                        if is_rendered(raw):
                            with Image.open(raw) as image:
                                fullres=image.convert('RGB')
                        else:
                            with rawpy.imread(str(raw)) as r:
                                sz=r.sizes; fullres=Image.fromarray(r.postprocess(use_camera_wb=True,user_flip=0,half_size=False))
                                if sz.crop_width>0 and sz.crop_height>0:
                                    sx=fullres.width/sz.width; sy=fullres.height/sz.height
                                    box=tuple(round(v) for v in (sz.crop_left_margin*sx,sz.crop_top_margin*sy,(sz.crop_left_margin+sz.crop_width)*sx,(sz.crop_top_margin+sz.crop_height)*sy))
                                    if box[2]<=fullres.width and box[3]<=fullres.height: fullres=fullres.crop(box)
                        if orientation in transforms: fullres=fullres.transpose(transforms[orientation])
                    refiner=matte; source=fullres
                else:
                    if base_matte is None:
                        status('BUSY','Loading ViTMatte Base')
                        from matte import MatteRefiner
                        base_matte=MatteRefiner(report=print)
                    refiner=base_matte; source=highres
                status('BUSY','Building confidence-adaptive trimap')
                probability=combine_probabilities(plan,probabilities)
                if direct_background and protected is not None:
                    probability=np.minimum(probability,1-protect_prob)
                Image.fromarray(np.rint(probability*255).astype('uint8')).save(debug/'last-probability.png')
                invert_for_matte=plan.invert or direct_background
                foreground=~combined if invert_for_matte else combined
                foreground_prob=1.0-probability if invert_for_matte else probability
                hair_region=None
                terms=' '.join(plan.include+plan.exclude).casefold()
                hair_related=bool(re.search(r'\b(hair|head|person|people|subject|background|portrait|face|human|man|woman|fur)\b',terms))
                if hair_related:
                    if len(plan.include)==1 and plan.include[0].casefold()=='hair' and not plan.exclude:
                        hair_region=foreground
                    else:
                        status('BUSY','Detecting hair detail for trimap')
                        hair_region,_=detect('hair')
                        if hair_region is not None: hair_region=hair_region & foreground
                protect_core=None
                if direct_background and person_core is not None:
                    from scipy import ndimage as ndi
                    protect_core=person_core.copy()
                    # Keep hair soft, but protect separately detected ear skin.
                    if hair_region is not None:
                        protect_core &= ~ndi.binary_dilation(hair_region,iterations=5)
                    if ear_core is not None: protect_core |= ear_core
                    protect_core &= foreground
                    print('Protected foreground core:',np.count_nonzero(protect_core),flush=True)
                status('BUSY','Refining uncertain regions')
                kwargs={'progress':tile_progress} if quality=='hd' else {}
                mask=refiner.refine(source,foreground,foreground_prob,debug_dir=debug,hair_region=hair_region,protect_core=protect_core,**kwargs)
                if invert_for_matte: mask=Image.fromarray(255-np.asarray(mask))
                mask.save(debug/'last-alpha.png')
            inverse={6:Image.Transpose.ROTATE_90,8:Image.Transpose.ROTATE_270,3:Image.Transpose.ROTATE_180}
            if orientation in inverse: mask=mask.transpose(inverse[orientation])
            if expected_count==-1 and not token and mask_name=='__MASKMLX_OFFLINE_TEST__':
                complete('OK','Offline mask test completed; Lightroom metadata unchanged'); continue
            check_stop()
            status('BUSY','Encoding lossless JPEG XL and ACR'); backup=apply_demo(raw,mask,mask_name,expected_count=expected_count,temporary_name=temporary_name,expected_sidecars=initial_sidecars,expected_raw=raw_sig)
            complete('OK',f'{count} detected region(s). {quality.upper()} mask encoded; ready for Lightroom. Backup: {backup.name}')
        except StopRequested as e:
            complete('ERROR',str(e))
        except Exception as e:
            traceback.print_exc(); complete('ERROR','Job failed: '+(str(e) or type(e).__name__))
if __name__=='__main__':
    try: main()
    except Exception as e: traceback.print_exc(); status('ERROR',str(e) or type(e).__name__); sys.exit(1)
