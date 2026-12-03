"""Embedded XMP and native TIFF mask directory support, fail closed."""
from pathlib import Path
import subprocess,struct,hashlib,os,shutil
from lxml import etree as ET
EXIFTOOL=shutil.which('exiftool') or '/opt/homebrew/bin/exiftool'
def exif(*args):
    return subprocess.check_output([EXIFTOOL,*map(str,args)],stderr=subprocess.PIPE)
def image_hash(path):
    if Path(path).suffix.lower() == '.dng':
        import rawpy
        with rawpy.imread(str(path)) as raw:
            pixels = raw.raw_image
            if pixels.ndim != 2 or raw.raw_pattern is None:
                raise ValueError('Only mosaic camera DNGs are supported')
            digest = hashlib.sha256()
            digest.update(str((pixels.shape, pixels.dtype.str)).encode())
            digest.update(pixels.tobytes())
            return digest.hexdigest()
    h=exif('-api','RequestAll=3','-s3','-ImageDataHash',path).strip()
    assert len(h)==32 and all(c in b'0123456789abcdefABCDEF' for c in h),'Cannot verify original image data'
    return h.decode()
def xmp_packet(path):
    x=exif('-b','-XMP',path)
    assert x,'Embedded XMP missing; save metadata first'
    ET.fromstring(x)
    return x

def tiff_directory(b):
    assert b[:4] in (b'II*\0',b'MM\0*'),'Unsupported TIFF (classic single-page required)'
    e='<' if b[:2]==b'II' else '>'
    off=struct.unpack_from(e+'I',b,4)[0]
    assert 8<=off<=len(b)-2
    n=struct.unpack_from(e+'H',b,off)[0]; assert off+2+12*n+4<=len(b)
    entries={struct.unpack_from(e+'H',b,off+2+12*i)[0]:b[off+2+12*i:off+2+12*(i+1)] for i in range(n)}
    assert len(entries)==n
    assert struct.unpack_from(e+'I',b,off+2+12*n)[0]==0,'Multi-page TIFF not supported'
    return e,entries
def tag_payload(b,e,entries,tag,typ):
    _,t,n,offset=struct.unpack(e+'HHII',entries[tag])
    assert t==typ
    size=n*(4 if typ==4 else 1)
    if size<=4:return entries[tag][8:8+size],n
    assert offset+size<=len(b)
    return b[offset:offset+size],n
def read_tiff_records(b):
    e,entries=tiff_directory(b)
    ds,n=tag_payload(b,e,entries,52540,1)
    offsets,k=tag_payload(b,e,entries,52541,4)
    sizes,m=tag_payload(b,e,entries,52542,4)
    assert 0<k==m<=10000 and n==16*k
    out={}
    for i,(off,size) in enumerate(zip(struct.unpack(e+'I'*k,offsets),struct.unpack(e+'I'*k,sizes))):
        assert off>=8 and off+size<=len(b)
        r=b[off:off+size];d=ds[16*i:16*(i+1)]
        assert hashlib.md5(r).digest()==d and d not in out,'Invalid embedded TIFF mask digest'
        out[d]=r
    return out
def write_tiff(b,xmp,records=None):
    e,entries=tiff_directory(b)
    out=bytearray(b)
    def append(data):
        out.extend(b'\0'*(-len(out)%2));off=len(out);out.extend(data);assert len(out)<2**32;return off
    def set_tag(tag,typ,count,data):
        if len(data)<=4:v=data.ljust(4,b'\0')
        else:v=struct.pack(e+'I',append(data))
        entries[tag]=struct.pack(e+'HHI',tag,typ,count)+v
    set_tag(700,1,len(xmp),xmp)
    if records is not None:
        old=read_tiff_records(b)
        assert all(records.get(d)==r for d,r in old.items()),'Existing TIFF mask records changed'
        # Reuse existing native raster offsets. Append only new records.
        off0,k=tag_payload(b,e,entries,52541,4)
        offsets=dict(zip(old,struct.unpack(e+'I'*k,off0)))
        for d,r in records.items():
            if d not in offsets: offsets[d]=append(r)
        set_tag(52540,1,16*len(records),b''.join(records))
        set_tag(52541,4,len(records),struct.pack(e+'I'*len(records),*(offsets[d] for d in records)))
        set_tag(52542,4,len(records),struct.pack(e+'I'*len(records),*(len(r) for r in records.values())))
    offset=append(struct.pack(e+'H',len(entries))+b''.join(entries[k] for k in sorted(entries))+b'\0'*4)
    struct.pack_into(e+'I',out,4,offset)
    result=bytes(out)
    if records is not None: assert read_tiff_records(result)==records
    return result
def write_xmp_copy(source,dest,xmp):
    shutil.copy2(source,dest)
    packet=dest.with_suffix('.maskmlx-xmp-packet')
    try:
        packet.write_bytes(xmp)
        exif('-overwrite_original','-P','-XMP<='+str(packet),dest)
        assert ET.tostring(ET.fromstring(xmp_packet(dest)),method='c14n')==ET.tostring(ET.fromstring(xmp),method='c14n'),'Embedded XMP verification failed'
    finally:packet.unlink(missing_ok=True)
