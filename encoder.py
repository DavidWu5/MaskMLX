"""Validated ACR pixel mask injection with image-specific native templates."""
import hashlib, struct, os, shutil, time, copy, uuid
from pathlib import Path
from lxml import etree as ET
import imagecodecs, numpy as np
from PIL import Image
CRS='{http://ns.adobe.com/camera-raw-settings/1.0/}'
RDF='{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
ROOT=Path(__file__).resolve().parent
TEMPLATES={}  # All published installs use native per-photo templates.
PREFIX=b'ACR\0\x01\0\0\0ARW\0'
def parse_acr(b):
    if not b: return {}
    assert len(b)>=20 and b[:8]==PREFIX[:8] and b[16:20]==b'\0'*4,'Unsupported ACR header'
    n=struct.unpack_from('<I',b,12)[0]; assert 0<n<=10000 and 20+32*n<=len(b),'Invalid ACR record count'
    out={}; end=20+32*n
    for i in range(n):
        pos=20+32*i; digest=b[pos:pos+16]; size,offset=struct.unpack_from('<QQ',b,pos+16)
        assert offset==end and offset+size<=len(b),'Unexpected ACR record layout'
        record=b[offset:offset+size]; assert hashlib.md5(record).digest()==digest,'ACR digest mismatch'
        assert digest not in out,'Duplicate ACR record'; out[digest]=record
        end=(offset+size+3)&~3
    assert end==len(b),'Unexpected ACR trailing data'
    return out
def pack_acr(records,prefix=PREFIX):
    assert records
    offset=20+32*len(records); header=bytearray(prefix+struct.pack('<II',len(records),0)); payload=bytearray()
    for digest,record in records.items():
        assert hashlib.md5(record).digest()==digest
        header+=digest+struct.pack('<QQ',len(record),offset)
        payload+=record; pad=(-len(record))%4; payload+=b'\0'*pad; offset+=len(record)+pad
    out=bytes(header+payload); assert parse_acr(out)==records
    return out
def raster_record(record,bitmap,w,h):
    t=record[16:]; assert t[:8]==b'II*\0\x08\0\0\0','Unsupported mask TIFF'
    n=struct.unpack_from('<H',t,8)[0]
    entries={struct.unpack_from('<H',t,i)[0]:struct.unpack_from('<HHII',t,i) for i in range(10,10+12*n,12)}
    required={254,256,257,258,259,262,277,284,322,323,324,325}
    assert set(entries)==required and n==len(required),'Unknown mask TIFF tags'
    val=lambda tag:entries[tag][3]
    assert val(259)==52546 and val(258)==8 and val(277)==1 and val(284)==1,'Unsupported TIFF compression or channels'
    # Validate native tile arrays and compressed data before replacing the raster.
    def values(tag):
        _,typ,count,v=entries[tag]; assert typ==4 and 0<count<=10000
        if count==1:return (v,)
        assert v+4*count<=len(t)
        return struct.unpack_from('<'+'I'*count,t,v)
    offsets,sizes=values(324),values(325)
    assert len(offsets)==len(sizes)==((val(256)+val(322)-1)//val(322))*((val(257)+val(323)-1)//val(323))
    assert all(o>=10+12*n+4 and o+z<=len(t) and z>0 for o,z in zip(offsets,sizes))
    im=np.asarray(bitmap.convert('L').resize((w,h),Image.Resampling.BILINEAR))
    j=imagecodecs.jpegxl_encode(im,lossless=True); assert np.array_equal(imagecodecs.jpegxl_decode(j),im)
    # Canonical one-tile raster; preserve all other known TIFF tags.
    updates={256:w,257:h,322:w,323:h,324:10+12*n+4,325:len(j)}
    head=bytearray(t[:10])
    for tag in sorted(entries):
        _,typ,count,v=entries[tag]
        if tag in updates: count=1;v=updates[tag]
        head.extend(struct.pack('<HHII',tag,typ,count,v))
    head.extend(b'\0'*4)
    return record[:16]+head+j
def refs(root):
    return {bytes.fromhex(el.get(CRS+'MaskDigest')) for el in root.iter() if el.get(CRS+'MaskDigest')}
def prepare(acr_bytes,xmp_bytes,bitmap,name,template=None,temporary_name=None):
    records=parse_acr(acr_bytes)
    root=ET.fromstring(xmp_bytes); assert refs(root)<=records.keys(),'Existing XMP references missing ACR records'
    prefix=acr_bytes[:12] if acr_bytes else PREFIX
    group=root.find('.//'+CRS+'MaskGroupBasedCorrections')
    temp=None
    if temporary_name:
        assert group is not None,'Native template missing'
        seq=group.find(RDF+'Seq')
        matches=[e for e in seq if e.find(RDF+'Description').get(CRS+'CorrectionName')==temporary_name]
        assert len(matches)==1,'Could not uniquely identify the newly created native mask'
        temp=matches[0]
        native=temp
        template_records=records
    else:
        assert template is not None,'Image-specific template required'
        template_root=ET.parse(str(template.with_suffix('.xmp'))).getroot()
        native=template_root.find('.//'+CRS+'MaskGroupBasedCorrections').find(RDF+'Seq')[0]
        template_records=parse_acr(template.with_suffix('.acr').read_bytes())
    new=copy.deepcopy(native); desc=new.find(RDF+'Description')
    items=desc.find(CRS+'CorrectionMasks').find(RDF+'Seq')
    assert len(items)==1,'Template must have exactly one mask component'
    item=items[0]
    assert item.get(CRS+'MaskSubType')=='1' and item.get(CRS+'What')=='Mask/Image','Native subject mask required'
    assert item.get(CRS+'MaskInverted')=='false' and item.get(CRS+'MaskBlendMode')=='0','Unexpected native mask state'
    for attr,val in desc.attrib.items():
        if attr.startswith(CRS+'Local') and attr!=CRS+'LocalCurveRefineSaturation':
            try: assert float(val)==0,'Native template contains non-neutral adjustments'
            except ValueError: raise ValueError('Unsupported native local adjustment')
    w,h=map(int,item.get(CRS+'FullMaskSize').split(',')); assert 0<w<=10000 and 0<h<=10000
    assert abs((bitmap.width/bitmap.height)/(w/h)-1)<.025,'Mask and native template aspect ratios do not agree'
    old=bytes.fromhex(item.get(CRS+'MaskDigest'))
    record=raster_record(template_records[old],bitmap,w,h)
    digest=hashlib.md5(record).digest()
    if digest in records: assert records[digest]==record
    records[digest]=record
    desc.set(CRS+'CorrectionName',name); desc.set(CRS+'CorrectionSyncID',uuid.uuid4().hex.upper())
    item.set(CRS+'MaskSyncID',uuid.uuid4().hex.upper()); item.set(CRS+'MaskName','SAM segmentation')
    item.set(CRS+'MaskDigest',digest.hex().upper()); item.set(CRS+'Origin','0,0')
    group=root.find('.//'+CRS+'MaskGroupBasedCorrections')
    if group is None:
        target=root.find('.//'+RDF+'RDF').find(RDF+'Description')
        group=ET.SubElement(target,CRS+'MaskGroupBasedCorrections'); ET.SubElement(group,RDF+'Seq')
    seq=group.find(RDF+'Seq'); assert seq is not None
    existing=[ET.tostring(e,method='c14n') for e in seq if e is not temp]
    if temp is None: seq.append(new)
    else: seq.replace(temp,new)
    assert existing==[ET.tostring(e,method='c14n') for e in seq if e is not new],'Existing mask changed'
    assert refs(root)<=records.keys()
    return pack_acr(records,prefix),ET.tostring(root.getroottree(),encoding='UTF-8',xml_declaration=False),desc.get(CRS+'CorrectionSyncID')
def apply_demo(raw,bitmap,name,expected_count=None,temporary_name=None,expected_sidecars=None,expected_raw=None,before_commit=lambda:None):
    from photo_support import validate,signature
    raw=validate(raw)
    from photo_support import has_embedded_metadata
    if has_embedded_metadata(raw):
        return apply_rendered(raw,bitmap,name,expected_count,temporary_name,expected_sidecars,expected_raw,before_commit=before_commit)
    assert raw in TEMPLATES or temporary_name,'Image-specific native template required'
    if expected_raw is not None: assert signature(raw)==expected_raw,'RAW changed during inference' 
    acr=raw.with_suffix('.acr'); xmp=raw.with_suffix('.xmp')
    old_a=acr.read_bytes() if acr.exists() else None; old_x=xmp.read_bytes()
    if expected_sidecars is not None: assert (old_a,old_x)==expected_sidecars,'Metadata changed during inference; retry'
    if expected_count is not None:
        old_root=ET.fromstring(old_x)
        old_group=old_root.find('.//'+CRS+'MaskGroupBasedCorrections')
        count=0 if old_group is None else len(old_group.find(RDF+'Seq'))
        assert count==expected_count,f'Catalog/sidecar mask count mismatch ({expected_count} vs {count}); save metadata before retrying'
    before_commit()
    output,x,sync=prepare(old_a,old_x,bitmap,name,TEMPLATES.get(raw),temporary_name)
    backup=(raw.parent/'backups' if raw in TEMPLATES else ROOT/'research'/'sidecar-backups')/str(time.time_ns()); backup.mkdir(parents=True)
    if old_a is not None: (backup/acr.name).write_bytes(old_a)
    (backup/xmp.name).write_bytes(old_x)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.maskmlx-', dir=raw.parent) as folder:
        stage = Path(folder)
        new_acr, new_xmp = stage/'new.acr', stage/'new.xmp'
        new_acr.write_bytes(output); new_xmp.write_bytes(x)
        if old_a is not None: (stage/'old.acr').write_bytes(old_a)
        assert expected_raw is None or signature(raw)==expected_raw,'RAW changed before commit'
        assert (acr.read_bytes() if acr.exists() else None)==old_a and xmp.read_bytes()==old_x,'Sidecars changed; abort'
        validate(raw)  # Recheck companion metadata before committing shared sidecars.
        # Cancellation is checked after staging, before either original changes.
        # Once the two-file commit starts, finish it or restore the first file.
        before_commit()
        os.replace(new_acr,acr)
        try:
            os.replace(new_xmp,xmp)
        except Exception:
            if old_a is None: acr.unlink(missing_ok=True)
            else: os.replace(stage/'old.acr',acr)
            raise
    return backup

def read_metadata(raw):
    from photo_support import has_embedded_metadata
    from rendered_metadata import xmp_packet,read_tiff_records,tiff_directory
    raw=Path(raw);acr=raw.with_suffix('.acr')
    if not has_embedded_metadata(raw): return (acr.read_bytes() if acr.exists() else None,raw.with_suffix('.xmp').read_bytes())
    x=xmp_packet(raw)
    if raw.suffix.lower() == '.dng':
        data = raw.read_bytes()
        _, entries = tiff_directory(data)
        table_tags = {52540, 52541, 52542}
        if table_tags.intersection(entries):
            if not table_tags.issubset(entries):
                raise ValueError('Incomplete embedded DNG mask table')
            if acr.exists():
                raise ValueError('DNG has both embedded tables and an ACR sidecar')
            return pack_acr(read_tiff_records(data)), x
        if not acr.exists():
            raise ValueError('DNG has no native mask table; save a Lightroom Subject mask first')
    if raw.suffix.lower() in ('.tif','.tiff'):
        assert not acr.exists(),'Unexpected external ACR for TIFF'
        return pack_acr(read_tiff_records(raw.read_bytes()),b'ACR\0\x01\0\0\0TIF\0'),x
    assert acr.exists(),'Native ACR missing'
    return acr.read_bytes(),x

def apply_rendered(raw,bitmap,name,expected_count,temporary_name,expected_sidecars,expected_raw,before_commit=lambda:None):
    from photo_support import signature
    from rendered_metadata import image_hash,write_tiff,write_xmp_copy,xmp_packet
    import tempfile
    assert temporary_name,'Native image-specific template required'
    assert expected_raw is None or signature(raw)==expected_raw,'Image changed during inference'
    old_a,old_x=read_metadata(raw)
    assert expected_sidecars is None or (old_a,old_x)==expected_sidecars,'Metadata changed during inference'
    r=ET.fromstring(old_x);seq=r.find('.//'+CRS+'MaskGroupBasedCorrections').find(RDF+'Seq')
    assert expected_count is None or len(seq)==expected_count,'Catalog metadata mask count mismatch'
    before_commit()
    a,x,_=prepare(old_a,old_x,bitmap,name,temporary_name=temporary_name)
    backup=ROOT/'research'/'sidecar-backups'/str(time.time_ns());backup.mkdir(parents=True)
    shutil.copy2(raw,backup/raw.name)
    acr=raw.with_suffix('.acr')
    dng = raw.suffix.lower() == '.dng'
    embedded = raw.suffix.lower() in ('.tif','.tiff') or (dng and not acr.exists())
    if not embedded: (backup/acr.name).write_bytes(old_a)
    (backup/'original-xmp.xml').write_bytes(old_x)
    before=image_hash(raw)
    fd,tmp=tempfile.mkstemp(prefix='.maskmlx-',suffix=raw.suffix,dir=raw.parent);os.close(fd);stage=Path(tmp)
    astage=stage.with_suffix('.acr')
    try:
        if embedded or dng:
            shutil.copy2(raw,stage)
            stage.write_bytes(write_tiff(raw.read_bytes(),x,parse_acr(a) if embedded else None))
            if not embedded: astage.write_bytes(a)
        else:
            write_xmp_copy(raw,stage,x);astage.write_bytes(a)
        assert image_hash(stage)==before,'Image data changed; aborting'
        assert ET.tostring(ET.fromstring(xmp_packet(stage)),method='c14n')==ET.tostring(ET.fromstring(x),method='c14n'),'Embedded XMP changed'
        assert expected_raw is None or signature(raw)==expected_raw,'Image changed before commit'
        assert read_metadata(raw)==(old_a,old_x),'Metadata changed before commit'
        before_commit()
        if not embedded: os.replace(astage,acr)
        try: os.replace(stage,raw)
        except Exception:
            if not embedded:
                restore=raw.parent/('.maskmlx-restore-'+acr.name);restore.write_bytes(old_a);os.replace(restore,acr)
            raise
        return backup
    finally:
        stage.unlink(missing_ok=True);astage.unlink(missing_ok=True)
