"""Guarded sidecar-only support for locally available proprietary RAWs."""
from pathlib import Path
import os,hashlib,time,json
ROOT=Path(__file__).resolve().parent
RAW_EXT={'.arw','.cr2','.cr3','.nef','.nrw','.raf','.orf','.rw2','.pef','.srw','.rwl','.iiq','.3fr','.fff','.mos','.mrw','.erf','.kdc','.dcr','.raw'}
RENDERED_EXT={'.jpg','.jpeg','.tif','.tiff','.png'}
def is_rendered(raw): return Path(raw).suffix.lower() in RENDERED_EXT
def sidecars(raw):
    raw=Path(raw)
    return raw.with_suffix('.xmp'),raw.with_suffix('.acr')
def validate(raw):
    raw=Path(raw).resolve(strict=True)
    if raw.suffix.lower() not in RAW_EXT|RENDERED_EXT or not raw.is_file(): raise ValueError('Select one locally available RAW, JPEG, TIFF or PNG')
    if is_rendered(raw) and (not os.access(raw,os.W_OK) or raw.is_symlink()): raise ValueError('Rendered file is not writable')
    if is_rendered(raw) and raw.with_suffix('.xmp').exists(): raise ValueError('Unexpected external XMP for rendered file; resolve metadata ambiguity first')
    if not os.access(raw.parent,os.W_OK): raise ValueError('Photo folder is not writable')
    for p in sidecars(raw):
        if p.is_symlink() or (p.exists() and (not p.is_file() or not os.access(p,os.W_OK))): raise ValueError('Unsafe or read-only sidecar: '+p.name)
    siblings=[p for p in raw.parent.iterdir() if p.stem.casefold()==raw.stem.casefold() and p.suffix.lower() in RAW_EXT|{'.dng','.jpg','.jpeg','.tif','.tiff','.psd','.png','.heic'} and p!=raw]
    if siblings: raise ValueError('Ambiguous same-stem image sidecars')
    return raw
def signature(p):
    st=p.stat();return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
def backup_before_save(raw,token):
    raw=validate(raw)
    if not token or not all(c.isdigit() or c=='-' for c in token): raise ValueError('Invalid transaction token')
    folder=ROOT/'research'/'transactions'/token;folder.mkdir(parents=True,exist_ok=False)
    meta={'raw':str(raw),'signature':signature(raw),'sidecars':{}}
    for p in sidecars(raw):
        meta['sidecars'][p.name]=p.exists()
        if p.exists(): (folder/p.name).write_bytes(p.read_bytes())
    if is_rendered(raw):
        from rendered_metadata import image_hash,tiff_directory
        from PIL import Image
        if raw.suffix.lower() in ('.tif','.tiff'): tiff_directory(raw.read_bytes())
        with Image.open(raw) as im:
            assert getattr(im,'n_frames',1)==1,'Multi-frame images are unsupported'
        from rendered_metadata import image_hash
        import shutil
        meta['image_data_hash']=image_hash(raw)
        shutil.copy2(raw,folder/raw.name)
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2))
    return folder
def debug_dir(raw):
    raw=Path(raw)
    p=ROOT/'research'/'debug'/hashlib.sha256(str(raw).encode()).hexdigest()[:20];p.mkdir(parents=True,exist_ok=True);return p
if __name__=='__main__':
    import sys
    try:
        if sys.argv[1]=='backup': print(backup_before_save(sys.argv[2],sys.argv[3]))
        elif sys.argv[1]=='validate': print(validate(sys.argv[2]))
        else: raise ValueError('Unknown command')
    except Exception as e:
        print(str(e),file=sys.stderr);sys.exit(1)
