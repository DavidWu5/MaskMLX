"""Offline regression checks: no Lightroom, model downloads or real photo edits."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from lxml import etree as ET
from PIL import Image

import encoder
import worker
from match_selection import SelectionCancelled, restrict_to_picks
from prompt_ops import parse_prompt, evaluate, combine_probabilities
from rendered_metadata import write_tiff, tiff_directory, tag_payload
from wait_for_template import check_template


def template():
    record = b'synthetic native mask record'
    digest = hashlib.md5(record).digest()
    acr = encoder.pack_acr({digest: record})
    C, R = encoder.CRS, encoder.RDF
    root = ET.Element('root')
    groups = ET.SubElement(ET.SubElement(root, C+'MaskGroupBasedCorrections'), R+'Seq')
    desc = ET.SubElement(ET.SubElement(groups, R+'li'), R+'Description')
    desc.set(C+'CorrectionName', 'Mask 1')
    item = ET.SubElement(ET.SubElement(ET.SubElement(desc, C+'CorrectionMasks'), R+'Seq'), R+'li')
    item.set(C+'What', 'Mask/Image')
    item.set(C+'MaskSubType', '1')
    item.set(C+'MaskDigest', digest.hex())
    return acr, ET.tostring(root), digest, record


class RequestTests(unittest.TestCase):
    def test_both_dialogs_cancel_and_legacy_picker_works(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(worker, 'stopping', return_value=False):
            root = Path(folder)
            token = '123-456'
            transaction = root/'research'/'transactions'/token
            transaction.mkdir(parents=True)
            for mode, marker_name in [('job-v2','job-open'), ('pick-v2','job-open'), ('pick-v1','picker-open')]:
                with self.subTest(mode=mode):
                    marker = transaction/marker_name
                    marker.touch()
                    worker.check_request_active(root, token, mode)
                    marker.unlink()
                    with self.assertRaises(SelectionCancelled):
                        worker.check_request_active(root, token, mode)
            worker.check_request_active(root, '', '')
            with self.assertRaises(ValueError):
                worker.check_request_active(root, '../bad', 'job-v2')

    def test_model_stop_takes_precedence(self):
        with patch.object(worker, 'stopping', return_value=True):
            with self.assertRaises(worker.StopRequested):
                worker.check_request_active(Path('.'), '123-456', 'job-v2')

    def test_tile_callback_checks_request_before_progress(self):
        with patch.object(worker, 'status') as status:
            def cancelled():
                raise SelectionCancelled('cancelled')
            with self.assertRaises(SelectionCancelled):
                worker.tile_progress('tile 1/4', cancelled)
            status.assert_not_called()


class SelectionTests(unittest.TestCase):
    def test_selected_masks_keep_exclusions(self):
        a = np.array([[1,1,0],[0,0,0]], dtype=bool)
        b = np.array([[0,1,1],[0,0,0]], dtype=bool)
        excluded = np.array([[0,1,0],[0,0,0]], dtype=bool)
        masks = {'people': a|b, 'hats': excluded}
        plan = parse_prompt('people excluding hats')
        combined, _, missing = evaluate(plan, lambda t: (masks[t], 1))
        self.assertFalse(missing)
        probabilities = combine_probabilities(plan, {k:v.astype(np.float32) for k,v in masks.items()})
        instances = [(m,m.astype(np.float32)) for m in (a,b)]
        for picks in ([0],[1],[0,1]):
            chosen, confidence = restrict_to_picks(instances,picks,combined,probabilities,False)
            self.assertFalse((chosen & excluded).any())
            self.assertFalse((confidence[excluded] > 0).any())
        inverted, confidence = restrict_to_picks(instances,[0],~(a|b),1-probabilities,True)
        np.testing.assert_array_equal(inverted,~a)
        np.testing.assert_array_equal(confidence,1-a.astype(np.float32))

    def test_orientation_roundtrip(self):
        image = Image.fromarray(np.arange(36,dtype=np.uint8).reshape(3,4,3))
        for orientation, inverse in ((1,1),(3,3),(6,8),(8,6)):
            self.assertEqual(worker.orient_image(worker.orient_image(image,orientation),inverse).tobytes(), image.tobytes())


class MetadataTests(unittest.TestCase):
    def test_acr_and_template(self):
        acr,xmp,digest,record = template()
        self.assertEqual(encoder.parse_acr(acr),{digest:record})
        with patch('wait_for_template.read_metadata',return_value=(acr,xmp)):
            check_template(Path('unused'),1,'Mask 1')
            with self.assertRaises(ValueError):
                check_template(Path('unused'),2,'Mask 1')
            with self.assertRaises(ValueError):
                check_template(Path('unused'),1,'Mask 2')

    def test_raw_jpeg_pair_requires_unambiguous_companion_metadata(self):
        from photo_support import validate,backup_before_save
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            raw=root/'photo.ARW';raw.write_bytes(b'raw placeholder')
            jpg=root/'photo.JPG';Image.new('RGB',(8,6)).save(jpg)
            before=(raw.read_bytes(),jpg.read_bytes())
            with patch('photo_support.ROOT',root):
                self.assertEqual(validate(raw),raw.resolve())
                backup=backup_before_save(raw,'123-456')
                self.assertTrue((backup/'manifest.json').is_file())
            self.assertEqual((raw.read_bytes(),jpg.read_bytes()),before)
            with self.assertRaisesRegex(ValueError,'Ambiguous same-stem'):
                validate(jpg)
            # A companion edited in Camera Raw could reference the shared ACR.
            from rendered_metadata import exif
            packet=root/'packet.xml'
            packet.write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HasSettings="True"/></rdf:RDF></x:xmpmeta>')
            exif('-overwrite_original','-XMP<='+str(packet),jpg)
            with self.assertRaisesRegex(ValueError,'Ambiguous same-stem'):
                validate(raw)

    def test_raw_jpeg_companion_rechecked_before_commit(self):
        acr,xmp,_,_=template()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);raw=root/'test.arw';raw.write_bytes(b'raw')
            jpg=raw.with_suffix('.jpg');Image.new('RGB',(8,6)).save(jpg)
            raw.with_suffix('.acr').write_bytes(acr)
            raw.with_suffix('.xmp').write_bytes(xmp)
            from rendered_metadata import exif
            def prepare(*args,**kwargs):
                # Simulate the companion acquiring Camera Raw settings after initial validation.
                packet=root/'packet.xml'
                packet.write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:HasSettings="True"/></rdf:RDF></x:xmpmeta>')
                exif('-overwrite_original','-XMP<='+str(packet),jpg)
                return b'new acr',b'new xmp','id'
            with patch.object(encoder,'ROOT',root),patch.object(encoder,'prepare',side_effect=prepare):
                with self.assertRaisesRegex(ValueError,'Ambiguous same-stem'):
                    encoder.apply_demo(raw,Image.new('L',(2,2)),'new',temporary_name='Mask 1')
            self.assertEqual(raw.with_suffix('.acr').read_bytes(),acr)
            self.assertEqual(raw.with_suffix('.xmp').read_bytes(),xmp)

    def test_tiff_pixel_preservation(self):
        _,xmp,_,_ = template()
        image = Image.new('RGB',(8,6),(11,22,33))
        source = io.BytesIO()
        image.save(source,format='TIFF')
        result = write_tiff(source.getvalue(),xmp)
        endian,entries = tiff_directory(result)
        self.assertEqual(tag_payload(result,endian,entries,700,1)[0],xmp)
        self.assertEqual(Image.open(io.BytesIO(result)).tobytes(),image.tobytes())

    def test_cancel_after_sidecar_staging_never_replaces_originals(self):
        acr,xmp,_,_ = template()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'test.arw'
            raw.write_bytes(b'original raw placeholder')
            raw.with_suffix('.acr').write_bytes(acr)
            raw.with_suffix('.xmp').write_bytes(xmp)
            with patch.object(encoder,'ROOT',root), patch.object(encoder,'prepare',return_value=(b'new acr',b'new xmp','id')), patch.object(encoder.os,'replace') as replace:
                def check():
                    if any(root.glob('.maskmlx-*/new.xmp')):
                        raise SelectionCancelled('cancelled after staging')
                with self.assertRaises(SelectionCancelled):
                    encoder.apply_demo(raw,Image.new('L',(2,2)),'new',temporary_name='Mask 1',before_commit=check)
                replace.assert_not_called()
            self.assertEqual(raw.with_suffix('.acr').read_bytes(),acr)
            self.assertEqual(raw.with_suffix('.xmp').read_bytes(),xmp)
            self.assertEqual(list(root.glob('.maskmlx-*')),[])

    def test_cancel_rendered_after_validation_never_replaces_original(self):
        acr,xmp,_,_ = template()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'test.jpg'
            Image.new('RGB',(8,6)).save(raw)
            original = raw.read_bytes()
            raw.with_suffix('.acr').write_bytes(acr)
            def stage_copy(source,dest,packet):
                dest.write_bytes(source.read_bytes())
            def check():
                if any(root.glob('.maskmlx-*.jpg')):
                    raise SelectionCancelled('cancelled after validation')
            with patch.object(encoder,'ROOT',root), patch.object(encoder,'read_metadata',return_value=(acr,xmp)), patch.object(encoder,'prepare',return_value=(b'new acr',xmp,'id')), patch('rendered_metadata.image_hash',return_value='pixel hash'), patch('rendered_metadata.xmp_packet',return_value=xmp), patch('rendered_metadata.write_xmp_copy',side_effect=stage_copy), patch.object(encoder.os,'replace') as replace:
                with self.assertRaises(SelectionCancelled):
                    encoder.apply_demo(raw,Image.new('L',(2,2)),'new',temporary_name='Mask 1',before_commit=check)
                replace.assert_not_called()
            self.assertEqual(raw.read_bytes(),original)
            self.assertEqual(raw.with_suffix('.acr').read_bytes(),acr)
            self.assertEqual(list(root.glob('.maskmlx-*')),[])


class GeneralPipelineTests(unittest.TestCase):
    def test_concepts_are_not_rewritten_or_expanded(self):
        for concept in ('sky','grass','head','human head','hair','fur','ear','person',
                        'people','portrait','background','photo background','image background',
                        'face','subject','red car','unknown object'):
            with self.subTest(concept=concept):
                plan = parse_prompt(concept)
                self.assertEqual(plan.include,(concept,))
                self.assertEqual(plan.exclude,())
                self.assertFalse(plan.invert)
                self.assertEqual(parse_prompt('object excluding '+concept).exclude,(concept,))
                self.assertEqual(parse_prompt('everything except '+concept).include,(concept,))
                self.assertTrue(parse_prompt('everything except '+concept).invert)

    def test_only_requested_terms_are_detected(self):
        binary = np.array([[True,False],[False,False]])
        for concept in ('head','background','person','sky','grass','unfamiliar object'):
            calls=[]
            def detect(term):
                calls.append(term)
                return binary,1
            result, count, missing = evaluate(parse_prompt(concept),detect)
            self.assertEqual(calls,[concept])
            self.assertEqual(count,1)
            self.assertEqual(missing,[])
            np.testing.assert_array_equal(result,binary)
            calls.clear()
            result, _, _ = evaluate(parse_prompt('everything except '+concept),detect)
            self.assertEqual(calls,[concept])
            np.testing.assert_array_equal(result,~binary)

    def test_trimap_preserves_cores_and_disconnected_components(self):
        from matte import make_trimap, constrain_alpha
        mask=np.zeros((100,100),bool)
        mask[20:70,20:70]=True
        mask[0,90]=True
        rgb=np.zeros((100,100,3),np.uint8)
        rgb[mask]=[210,120,50]
        _, trimap, stats=make_trimap(mask,(100,100),mask.astype(np.float32),image=Image.fromarray(rgb))
        self.assertEqual(trimap[45,45],255)
        self.assertEqual(trimap[90,90],0)
        self.assertEqual(trimap[0,90],255)
        self.assertGreater(stats['unknown'],0)
        alpha=constrain_alpha(np.full(mask.shape,128,np.uint8),trimap,mask)
        self.assertTrue(np.all(alpha[trimap==255]==255))
        self.assertTrue(np.all(alpha[trimap==0]==0))

    def test_tiled_refinement_uses_general_trimap_and_preserves_hard_labels(self):
        from tiled_matte import TiledMatte
        from matte import make_trimap
        mask=np.zeros((80,80),bool);mask[10:70,10:70]=True
        image=Image.new('RGB',(80,80),'gray')
        model=TiledMatte.__new__(TiledMatte)
        model.report=lambda _:None
        model.device='test'
        model.predict=lambda image,tri: np.full(tri.shape,.6,np.float32)
        progress=[]
        alpha=np.asarray(model.refine(image,mask,mask.astype(np.float32),progress=progress.append))
        _,tri,_=make_trimap(mask,image.size,mask.astype(np.float32),image=image)
        self.assertEqual(alpha.shape,mask.shape)
        self.assertTrue(progress)
        self.assertTrue(np.all(alpha[tri==255]==255))
        self.assertTrue(np.all(alpha[tri==0]==0))
        self.assertTrue(np.any((alpha>0)&(alpha<255)))


if __name__ == '__main__':
    unittest.main()
