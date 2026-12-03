"""Processing-resolution protocol, exact geometry and backward compatibility."""
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from processing_resolution import parse_resolution, request_resolution, scaled_size, resize_processing
from worker import decode_image, decode_processing_image, orient_image
from types import SimpleNamespace
import numpy as np


class ResolutionTests(unittest.TestCase):
    def test_legacy_and_non_hd_jobs(self):
        legacy=['photo','prompt','token','hd','mask','1','Mask 1','job-v2']
        self.assertEqual(request_resolution(legacy,'hd'),100)
        self.assertEqual(request_resolution(legacy+['20'],'hd'),20)
        self.assertEqual(request_resolution(legacy+['20'],'fast'),100)
        self.assertEqual(request_resolution(legacy+['20'],'base'),100)

    def test_validation(self):
        for invalid in ('0','19','101','50.5','nan','20%','-20','20\n50'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                parse_resolution(invalid)
        for valid in range(20,101):
            self.assertEqual(parse_resolution(str(valid)),valid)

    def test_linear_dimensions_and_rounding(self):
        self.assertEqual(scaled_size((6000,4000),20),(1200,800))
        self.assertEqual(scaled_size((6000,4000),50),(3000,2000))
        self.assertEqual(scaled_size((7728,5149),50),(3864,2575))
        self.assertEqual(scaled_size((1,1),20),(1,1))

    def test_100_percent_is_identity(self):
        image=Image.new('RGB',(101,53))
        self.assertIs(resize_processing(image,image.size,100),image)

    def test_half_decode_avoids_full_decode(self):
        image=Image.new('RGB',(3000,2000))
        with patch('worker.decode_image',return_value=(image,(6000,4000))) as decode:
            reduced,native=decode_processing_image(Path('test.dng'),20)
        decode.assert_called_once_with(Path('test.dng'),half_size=True,with_native_size=True)
        self.assertEqual(reduced.size,(1200,800))
        self.assertEqual(native,(6000,4000))

    def test_unknown_or_large_geometry_mismatch_falls_back(self):
        small=Image.new('RGB',(30,20))
        full=Image.new('RGB',(65,45))
        for geometry in (None,full.size):
            with patch('worker.decode_image',side_effect=[(small,geometry),(full,full.size)]) as decode:
                reduced,native=decode_processing_image(Path('test.raf'),50)
            self.assertEqual(decode.call_count,2)
            self.assertEqual(reduced.size,(33,23))
            self.assertEqual(native,full.size)

    def test_verified_half_rounding_avoids_full_decode(self):
        small=Image.new('RGB',(30,20))
        with patch('worker.decode_image',return_value=(small,(61,41))) as decode:
            reduced,native=decode_processing_image(Path('test.raf'),50)
        self.assertEqual(decode.call_count,1)
        self.assertEqual(reduced.size,(31,21))
        self.assertEqual(native,(61,41))
        with self.assertRaises(ValueError):
            resize_processing(small,native,50)
        with self.assertRaises(ValueError):
            resize_processing(small,(65,45),50,allow_half_rounding=True)

    def test_above_50_uses_full_decode(self):
        image=Image.new('RGB',(100,200))
        with patch('worker.decode_image',return_value=(image,image.size)) as decode:
            reduced,native=decode_processing_image(Path('test.jpg'),75)
        decode.assert_called_once_with(Path('test.jpg'),half_size=False,with_native_size=True)
        self.assertEqual(reduced.size,(75,150))

    def test_already_cropped_sensor_avoids_redecode(self):
        from unittest.mock import MagicMock
        # Odd native height and nonzero sensor margins, as in the RAF regression.
        sizes=SimpleNamespace(width=80,height=51,pixel_aspect=1.0,
                              crop_width=80,crop_height=51,crop_left_margin=12,
                              crop_top_margin=24,left_margin=12,top_margin=24)
        raw=MagicMock()
        raw.sizes=sizes
        raw.postprocess.return_value=np.full((26,40,3),127,np.uint8)
        reader=MagicMock()
        reader.return_value.__enter__.return_value=raw
        with patch('rawpy.imread',reader):
            reduced,native=decode_processing_image(Path('already-cropped.raf'),30)
        self.assertEqual(native,(80,51))
        self.assertEqual(reduced.size,(24,15))
        self.assertEqual(reader.call_count,1)
        raw.postprocess.assert_called_once_with(use_camera_wb=True,user_flip=0,half_size=True)

    def test_unambiguous_sensor_coordinates_are_normalized(self):
        from unittest.mock import MagicMock
        sizes=SimpleNamespace(width=80,height=60,pixel_aspect=1.0,
                              crop_width=76,crop_height=56,crop_left_margin=12,
                              crop_top_margin=12,left_margin=10,top_margin=10)
        raw=MagicMock();raw.sizes=sizes
        arr=np.arange(30*40*3,dtype=np.uint8).reshape(30,40,3)
        raw.postprocess.return_value=arr
        reader=MagicMock();reader.return_value.__enter__.return_value=raw
        with patch('rawpy.imread',reader):
            image,native=decode_image(Path('sensor-relative.raf'),half_size=True,with_native_size=True)
        self.assertEqual(native,(76,56))
        np.testing.assert_array_equal(np.asarray(image),arr[1:29,1:39])

    def test_inconsistent_full_size_crop_is_not_trusted(self):
        from unittest.mock import MagicMock
        sizes=SimpleNamespace(width=80,height=60,pixel_aspect=1.0,
                              crop_width=80,crop_height=60,crop_left_margin=9,
                              crop_top_margin=9,left_margin=12,top_margin=24)
        raw=MagicMock();raw.sizes=sizes
        raw.postprocess.return_value=np.zeros((30,40,3),np.uint8)
        reader=MagicMock();reader.return_value.__enter__.return_value=raw
        with patch('rawpy.imread',reader):
            _,native=decode_image(Path('invalid.raf'),half_size=True,with_native_size=True)
        self.assertIsNone(native)

    def test_oriented_dimensions(self):
        image=Image.new('RGB',(1200,800))
        self.assertEqual(orient_image(image,6).size,(800,1200))
        self.assertEqual(orient_image(orient_image(image,6),8).size,(1200,800))


if __name__=='__main__':unittest.main()
