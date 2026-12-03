import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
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

def check_request_active(root, token, mode):
    check_stop()
    markers = {'pick-v1': 'picker-open', 'job-v2': 'job-open', 'pick-v2': 'job-open'}
    if mode in markers:
        from match_selection import SelectionCancelled
        if not re.fullmatch(r'[0-9]+-[0-9]+', token):
            raise ValueError('Invalid request token')
        if not (root/'research'/'transactions'/token/markers[mode]).is_file():
            raise SelectionCancelled('Mask request cancelled')


def tile_progress(message, check_active=check_stop):
    check_active()
    status('BUSY',message)

def decode_image(path, *, half_size, with_native_size=False):
    from PIL import Image
    from photo_support import is_rendered

    if is_rendered(path):
        with Image.open(path) as image:
            rgb=image.convert('RGB')
        return (rgb,rgb.size) if with_native_size else rgb

    import rawpy

    with rawpy.imread(str(path)) as raw:
        sizes = raw.sizes
        image = Image.fromarray(raw.postprocess(use_camera_wb=True, user_flip=0, half_size=half_size))
    # Half-size demosaic avoids building a native-resolution RGB buffer.
    # Use LibRaw's active dimensions only for conventional sensor geometry;
    # unusual layouts fall back to the full decode in decode_processing_image.
    native_size=image.size if not half_size else None
    if half_size and sizes.pixel_aspect==1.0:
        candidate=(sizes.width,sizes.height)
        if all(abs(2*d-n)<=1 for d,n in zip(image.size,candidate)):
            native_size=candidate
    if sizes.crop_width > 0 and sizes.crop_height > 0:
        crop_size=(sizes.crop_width,sizes.crop_height)
        active_size=(sizes.width,sizes.height)
        # LibRaw may already have applied the camera crop. The reported crop
        # origin can still be in sensor coordinates, even when the decoded
        # active area is exactly the intended crop. Do not crop it twice.
        origin=(sizes.crop_left_margin,sizes.crop_top_margin)
        if (crop_size==active_size and native_size==active_size
                and origin in ((0,0),(sizes.left_margin,sizes.top_margin))):
            return (image,native_size) if with_native_size else image
        scale_x = image.width / sizes.width
        scale_y = image.height / sizes.height
        left, top = sizes.crop_left_margin, sizes.crop_top_margin
        def valid_origin(x,y):
            return (0<=x<x+sizes.crop_width<=sizes.width
                    and 0<=y<y+sizes.crop_height<=sizes.height)
        sensor_origin=(left-sizes.left_margin,top-sizes.top_margin)
        # Preserve the established coordinate convention for ambiguous crops
        # (both interpretations fit). For an unambiguous sensor-relative crop
        # use its active-area coordinates regardless of file format.
        if path.suffix.lower() == '.dng':
            left,top=sensor_origin
        elif not valid_origin(left,top) and valid_origin(*sensor_origin):
            left,top=sensor_origin
        box = (
            round(left * scale_x),
            round(top * scale_y),
            round((left + sizes.crop_width) * scale_x),
            round((top + sizes.crop_height) * scale_y),
        )
        if 0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height:
            image = image.crop(box)
            if native_size is not None:
                if not half_size:
                    native_size=image.size
                elif (0<=left<left+sizes.crop_width<=native_size[0]
                      and 0<=top<top+sizes.crop_height<=native_size[1]):
                    native_size=(sizes.crop_width,sizes.crop_height)
                else:
                    native_size=None
        elif path.suffix.lower() == '.dng':
            raise ValueError('DNG crop lies outside the decoded sensor image')
        elif half_size:
            native_size=None
    if half_size and native_size is not None and not all(abs(2*d-n)<=2 for d,n in zip(image.size,native_size)):
        native_size=None
    return (image,native_size) if with_native_size else image


def decode_processing_image(path, percent, *, progress=lambda message:None):
    from processing_resolution import resize_processing, scaled_size, verified_half_rounding
    # LibRaw half-size is safe for the requested resolution up to 50% only
    # when the reported native geometry agrees with the decoded image.
    half=percent<=50
    started=time.perf_counter()
    progress('Decoding reduced-resolution image' if half else 'Decoding full-resolution image')
    image,native=decode_image(path,half_size=half,with_native_size=True)
    print(f'Image decode ({"half" if half else "full"}): {time.perf_counter()-started:.3f}s; decoded {image.size}; native {native}',flush=True)
    rounding=half and verified_half_rounding(image.size,native,percent)
    if native is None or (not rounding and any(a>b for a,b in zip(scaled_size(native,percent),image.size))):
        rounding=False
        progress('Decoding full-resolution image (geometry fallback)')
        started=time.perf_counter()
        image,native=decode_image(path,half_size=False,with_native_size=True)
        print(f'Image decode fallback: {time.perf_counter()-started:.3f}s',flush=True)
    progress(f'Resizing image to {percent}%')
    started=time.perf_counter()
    result=resize_processing(image,native,percent,allow_half_rounding=rounding)
    print(f'Image resize: {time.perf_counter()-started:.3f}s; {result.size}',flush=True)
    return result,native

def orient_image(image, orientation):
    from PIL import Image

    transforms = {
        1: None,
        3: Image.Transpose.ROTATE_180,
        6: Image.Transpose.ROTATE_270,
        8: Image.Transpose.ROTATE_90,
    }
    if orientation not in transforms:
        raise ValueError('Unsupported orientation')
    transform = transforms[orientation]
    return image if transform is None else image.transpose(transform)

def main():
    status('LOADING','Loading SAM 3 MLX (first run downloads weights)')
    import numpy as np, mlx.core as mx
    from PIL import Image
    from sam_backend import build_processors
    from encoder import TEMPLATES,apply_demo,read_metadata
    from photo_support import validate,signature,debug_dir,is_rendered,has_embedded_metadata
    from prompt_ops import parse_prompt, evaluate, combine_probabilities
    from match_selection import SelectionCancelled, pick_instances, restrict_to_picks
    from crop_cache import CropEmbeddingCache
    from processing_resolution import request_resolution
    (RUN/'picker-worker.txt').write_text(str(os.getpid()))
    (RUN/'request-worker.txt').write_text(str(os.getpid()))
    (RUN/'resolution-worker.txt').write_text(str(os.getpid()))
    p,local_p,backend_label=build_processors()
    local_backend=os.environ.get('MASKMLX_LOCAL_BACKEND','auto')
    if local_backend not in ('auto','medmlx','apple'):
        raise ValueError('MASKMLX_LOCAL_BACKEND must be auto, medmlx or apple')
    apple_runner=None
    if local_backend!='medmlx':
        import atexit
        from apple_sam3 import AppleSAM3Runner
        try:
            apple_runner=AppleSAM3Runner(ROOT,log_dir=RUN)
        except FileNotFoundError as exc:
            if local_backend=='apple':
                raise
            print('Apple SAM 3 Lite not installed; using existing MedMLX local backend:',exc,flush=True)
        if apple_runner is not None:
            atexit.register(apple_runner.close)
            backend_label=backend_label.rsplit('-local',1)[0]+'-local-apple-coreai336'
            print('Local crop backend: Apple SAM 3 Lite, Core AI (preferred Neural Engine; placement is runtime-dependent)',flush=True)
    print("SAM backend:",backend_label,flush=True)
    cached_path=None; cached_signature=None; cached=None; im=None; highres=None; fullres=None; matte=None; base_matte=None; status('READY','Model ready — local GPU')
    cached_input = None
    crop_cache=CropEmbeddingCache(max_bytes=int(os.environ.get("MASKMLX_CROP_CACHE_MB","1536"))*1024**2)
    progressive=os.environ.get("MASKMLX_PROGRESSIVE_CROPS","1")!="0"
    save_helper=None
    while True:
        if stopping():
            if save_helper is not None and save_helper.poll() is None:
                save_helper.terminate()
                try: save_helper.wait(timeout=1)
                except subprocess.TimeoutExpired: save_helper.kill(); save_helper.wait()
            for name in ('job.txt','confirm-request.txt','stop-request.txt'):
                (RUN/name).unlink(missing_ok=True)
            if apple_runner is not None: apple_runner.close()
            status('OFFLINE','Model stopped')
            # Only remove our own PID file. No metadata writes follow this.
            try:
                if (RUN/'pid').read_text().strip()==str(os.getpid()): (RUN/'pid').unlink()
            except FileNotFoundError: pass
            return
        confirm=RUN/'confirm-request.txt'
        if confirm.exists():
            action=confirm.read_text().strip(); confirm.unlink()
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
        status('BUSY','Preparing request')
        if save_helper is not None:
            if save_helper.poll() is None: save_helper.terminate()
            try: save_helper.wait(timeout=1)
            except subprocess.TimeoutExpired: save_helper.kill(); save_helper.wait()
            save_helper=None
        token = ''
        def complete(kind,message):
            if token:
                t=RUN/'result.tmp'; t.write_text(token+'\n'+kind+'\n'+message); os.replace(t,RUN/'result.txt')
            status('READY',message)
        try:
            try:
                request = job.read_text(encoding='utf-8')
            finally:
                job.unlink(missing_ok=True)
            parts = request.split('\n', 8)
            token = parts[2] if len(parts) > 2 else ''
            if len(parts) < 2:
                raise ValueError('Job request is missing the photo or prompt')
            path, prompt = parts[:2]
            quality = parts[3].strip() if len(parts) > 3 else 'fast'
            mask_name = parts[4] if len(parts) > 4 else 'SAM: ' + prompt
            expected_count = int(parts[5]) if len(parts) > 5 else None
            temporary_name = parts[6].strip() if len(parts) > 6 else None
            mode = parts[7].strip() if len(parts) >= 8 else ''
            resolution = request_resolution(parts,quality)
            if mode not in ('', 'pick-v1', 'job-v2', 'pick-v2'):
                raise ValueError('Unsupported request protocol')
            interactive = mode in ('pick-v1', 'pick-v2')

            def check_active():
                check_request_active(ROOT, token, mode)

            raw = Path(path)
            prompt = prompt.strip()
            check_active()
            raw=validate(raw); assert 0<len(prompt)<=300,'Enter a short object description'
            offline=expected_count==-1 and not token and mask_name=='__MASKMLX_OFFLINE_TEST__'
            assert raw in TEMPLATES or temporary_name or offline,'Image-specific native template required'
            rendered = is_rendered(raw)
            raw_sig=signature(raw)
            initial_sidecars=read_metadata(raw)
            if has_embedded_metadata(raw) and token:
                from rendered_metadata import image_hash
                manifest=ROOT/'research'/'transactions'/token/'manifest.json'
                original=json.loads(manifest.read_text())
                assert original['raw']==str(raw) and original['image_data_hash']==image_hash(raw),'Image data changed during Lightroom metadata save' 
            debug=debug_dir(raw)
            plan=parse_prompt(prompt)
            orientation_tag = re.search(r'tiff:Orientation="(\d+)"', initial_sidecars[1].decode('utf-8'))
            orientation = int(orientation_tag.group(1)) if orientation_tag else 1
            if raw.suffix.lower() == '.dng':
                from rendered_metadata import exif
                camera_orientation = exif('-n','-s3','-IFD0:Orientation',raw).strip()
                if camera_orientation: orientation = int(camera_orientation)
            if rendered:
                with Image.open(raw) as image:
                    orientation=int(image.getexif().get(274,orientation))
            key=(raw_sig,orientation,resolution)
            crop_cache.set_scope((raw,orientation,backend_label))
            if apple_runner is not None: apple_runner.set_scope((raw,orientation,backend_label))
            if cached_path!=raw or cached_signature!=key:
                status('BUSY','Preparing image and encoding')
                check_active()
                next_fullres=None
                if resolution<100:
                    # At reduced HD settings every downstream stage receives
                    # the same scaled source, including the local SAM crops.
                    status('BUSY',f'Preparing {resolution}% processing image')
                    scaled,native_size=decode_processing_image(raw,resolution,progress=lambda msg:status("BUSY",msg))
                    next_fullres=orient_image(scaled,orientation)
                    next_image=next_fullres.copy()
                    print(f'HD processing resolution: {resolution}% of {native_size}, oriented {next_fullres.size}',flush=True)
                else:
                    # Keep the existing 100%/Fast/Base path pixel-equivalent.
                    next_image=decode_image(raw,half_size=True)
                    if rendered:
                        next_image.thumbnail((2880,2880),Image.Resampling.LANCZOS)
                    next_image=orient_image(next_image,orientation)
                next_highres=next_image.copy()
                next_highres.thumbnail((2880,2880))
                next_image.thumbnail((1920,1920))
                # Hash the exact oriented RGB input. A metadata rewrite can change
                # the file signature while leaving every SAM input pixel intact.
                model_input = (next_image.size, orientation, hashlib.sha256(next_image.tobytes()).digest())
                if cached_path != raw or cached_input != model_input:
                    check_active()
                    status("BUSY","Encoding global SAM image")
                    cached = p.set_image(next_image)
                    cached_input = model_input
                else:
                    print('Reusing SAM image embedding after file change', flush=True)
                # A thumbnail can match even when fine detail at HD scale changes.
                im, highres, fullres = next_image, next_highres, next_fullres
                cached_path, cached_signature = raw, key
            probabilities={}
            concept_masks={}
            instances = []
            def detect(term, collect=False):
                check_active()
                p.reset_all_prompts(cached)
                result=p.set_text_prompt(term,cached)
                mx.eval(result['masks'],result['scores'])
                check_active()
                scores=np.asarray(result['scores'])
                print('Concept:',term,'instances:',len(scores),flush=True)
                if not len(scores): return None,0
                a=np.asarray(result['masks']).reshape(-1,im.height,im.width)
                prob = None
                if quality in ('hd','base'):
                    # The installed processor calls this mask_logits, but it
                    # already applied sigmoid. Do not sigmoid it again.
                    mx.eval(result['mask_logits'])
                    prob=np.asarray(result['mask_logits'],dtype=np.float32).reshape(-1,im.height,im.width)
                    assert np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1,'Invalid SAM pixel probabilities'
                    probabilities[term]=np.max(prob,axis=0)
                if collect:
                    for i, mask in enumerate(a):
                        if mask.any():
                            instances.append((mask, None if prob is None else prob[i]))
                union=np.any(a,axis=0)
                concept_masks[term]=union
                return union,len(scores)
            def detect_prompt(term):
                return detect(term, collect=interactive and term in plan.include)

            combined,count,missing=evaluate(plan,detect_prompt,lambda msg:status('BUSY',msg))
            check_active()
            if missing:
                complete('NONE','No matching objects found for: '+', '.join(missing)+'; no files changed'); continue
            probability = combine_probabilities(plan, probabilities) if quality in ('hd','base') else None
            picked_subset=False
            if interactive and len(instances) > 1:
                check_active()
                status('PICKING',f'Choose from {len(instances)} matches')
                picks = pick_instances(im, instances, ROOT/'matchpicker', RUN, check_active)
                check_active()
                if picks is not None:
                    combined, probability = restrict_to_picks(instances, picks, combined, probability, plan.invert)
                    count = len(picks)
                    picked_subset=len(picks)<len(instances)
                status('BUSY','Combining mask regions')
            instances.clear()
            check_active()
            if not np.any(combined):
                complete('NONE','Mask is empty after combining; no files changed'); continue
            semantic_evidence=None
            if quality=='hd':
                collect_evidence=not plan.exclude and not picked_subset
                global_maps=probabilities.copy() if collect_evidence else {}
                local_maps={}
                # The global masks stay available for inspection, and local
                # crops never mutate the cached global SAM image embedding.
                Image.fromarray(combined.astype('uint8')*255).save(debug/'last-global-mask.png')
                if fullres is None:
                    check_active()
                    status('BUSY','Decoding full-resolution image')
                    fullres=orient_image(decode_image(raw, half_size=False), orientation)
                terms=tuple(dict.fromkeys(plan.include+plan.exclude))
                # Never let a local crop reintroduce a match explicitly
                # rejected by the user. For now, subsets retain ordinary HD.
                if not picked_subset and len(terms)<=6:
                    from local_segmentation import refine_local
                    remaining=6
                    cache_before=(crop_cache.hits,crop_cache.misses)
                    for i,term in enumerate(terms):
                        check_active()
                        budget=remaining//(len(terms)-i)
                        def infer_crop(crop):
                            check_active()
                            if apple_runner is not None:
                                if apple_runner.proc is None or apple_runner.proc.poll() is not None:
                                    status('BUSY','Loading Apple SAM 3 Lite (Core AI)')
                                    apple_runner.start(check_active)
                                    status('BUSY','Local SAM crop inference')
                                started=time.perf_counter()
                                predictions=apple_runner.infer(crop,term,check_active)
                                elapsed=time.perf_counter()-started
                                print(f'Apple SAM 3 Lite 336: {elapsed:.3f}s (native {apple_runner.last_seconds:.3f}s), {len(predictions)} instances',apple_runner.last_timing,flush=True)
                                return predictions
                            local_state,hit=crop_cache.get(crop,local_p.set_image)
                            check_active()
                            if hit: print("Local SAM crop embedding cache hit",flush=True)
                            try:
                                result=local_p.set_text_prompt(term,local_state)
                                mx.eval(result['mask_logits'],result['scores'])
                                check_active()
                                scores=np.asarray(result['scores'])
                                maps=np.asarray(result['mask_logits'],dtype=np.float32).reshape(-1,crop.height,crop.width)
                                return list(zip(maps,scores))
                            finally:
                                # Prompt containers are isolated from cached image features.
                                local_p.reset_all_prompts(local_state)
                        local_evidence={} if collect_evidence else None
                        concept_masks[term],probabilities[term],stats=refine_local(
                            fullres,concept_masks[term],probabilities[term],infer_crop,
                            budget=budget,progressive=progressive,check_active=check_active,
                            progress=lambda msg:status('BUSY',msg),evidence=local_evidence)
                        if collect_evidence:local_maps[term]=local_evidence
                        remaining-=stats['executed']
                        print('Local SAM:',term,stats,flush=True)
                    if apple_runner is None:
                        print('Local SAM cache:',{'hits':crop_cache.hits-cache_before[0],
                              'misses':crop_cache.misses-cache_before[1],'entries':len(crop_cache.entries),
                              'MiB':round(crop_cache.bytes/1024**2,1)},flush=True)
                    # Apply requested Boolean operations after per-concept
                    # fusion, so exclusions are not overwritten by refinement.
                    combined,_,missing=evaluate(plan,lambda term:(concept_masks[term],1))
                    if missing:
                        raise RuntimeError('Local segmentation lost a requested concept')
                    probability=combine_probabilities(plan,probabilities)
                else:
                    print('Local SAM skipped: explicit match subset or more than six concepts',flush=True)
                if collect_evidence:
                    from trimap import combine_union
                    # Both ordinary unions and explicit complements are
                    # matted in the original positive polarity.
                    semantic_evidence=combine_union(global_maps,local_maps)
                check_active()
                if not np.any(combined):
                    complete('NONE','Mask is empty after local segmentation; no files changed'); continue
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
                        check_active()
                        status('BUSY','Decoding full-resolution image')
                        fullres = orient_image(decode_image(raw, half_size=False), orientation)
                    refiner=matte; source=fullres
                else:
                    if base_matte is None:
                        status('BUSY','Loading ViTMatte Base')
                        from matte import MatteRefiner
                        base_matte=MatteRefiner(report=print)
                    refiner=base_matte; source=highres
                status('BUSY','Building evidence-driven trimap')
                Image.fromarray(np.rint(probability*255).astype('uint8')).save(debug/'last-probability.png')
                # Explicit Boolean complements are refined in their original
                # polarity, then inverted back. No concept changes matting.
                foreground=~combined if plan.invert else combined
                foreground_prob=1.0-probability if plan.invert else probability
                status('BUSY','Refining uncertain regions')
                check_active()
                protected_label=(255 if plan.invert else 0) if (plan.exclude or picked_subset) else None
                kwargs=dict(check_active=check_active,protected_label=protected_label,evidence=semantic_evidence)
                if quality=='hd':
                    kwargs['progress']=lambda message: tile_progress(message,check_active)
                mask=refiner.refine(source,foreground,foreground_prob,debug_dir=debug,**kwargs)
                check_active()
                if plan.invert: mask=Image.fromarray(255-np.asarray(mask))
                mask.save(debug/'last-alpha.png')
                if quality=='hd':
                    print(f'HD alpha at {resolution}%: {mask.width}x{mask.height}; encoder resizes to Lightroom template',flush=True)
            mask = orient_image(mask, {6: 8, 8: 6}.get(orientation, orientation))
            if offline:
                complete('OK','Offline mask test completed; Lightroom metadata unchanged'); continue
            check_active()
            status('BUSY','Encoding lossless JPEG XL and ACR'); backup=apply_demo(raw,mask,mask_name,expected_count=expected_count,temporary_name=temporary_name,expected_sidecars=initial_sidecars,expected_raw=raw_sig,before_commit=check_active)
            complete('OK',f'{count} detected region(s). {quality.upper()} mask encoded; ready for Lightroom. Backup: {backup.name}')
        except SelectionCancelled as e:
            complete('CANCELLED',str(e))
        except StopRequested as e:
            complete('ERROR',str(e))
        except Exception as e:
            traceback.print_exc(); complete('ERROR','Job failed: '+(str(e) or type(e).__name__))
if __name__=='__main__':
    try: main()
    except Exception as e: traceback.print_exc(); status('ERROR',str(e) or type(e).__name__); sys.exit(1)
