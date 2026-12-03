"""Processing-resolution protocol, exact geometry and backward compatibility."""
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from processing_resolution import parse_resolution, request_resolution, scaled_size, resize_processing
from worker import decode_processing_image, orient_image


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

    def test_odd_size_or_unknown_geometry_falls_back(self):
        small=Image.new('RGB',(30,20))
        full=Image.new('RGB',(61,41))
        for geometry in (None,(61,41)):
            with patch('worker.decode_image',side_effect=[(small,geometry),(full,full.size)]) as decode:
                reduced,native=decode_processing_image(Path('test.raf'),50)
            self.assertEqual(decode.call_count,2)
            self.assertEqual(reduced.size,(31,21))
            self.assertEqual(native,full.size)

    def test_above_50_uses_full_decode(self):
        image=Image.new('RGB',(100,200))
        with patch('worker.decode_image',return_value=(image,image.size)) as decode:
            reduced,native=decode_processing_image(Path('test.jpg'),75)
        decode.assert_called_once_with(Path('test.jpg'),half_size=False,with_native_size=True)
        self.assertEqual(reduced.size,(75,150))

    def test_oriented_dimensions(self):
        image=Image.new('RGB',(1200,800))
        self.assertEqual(orient_image(image,6).size,(800,1200))
        self.assertEqual(orient_image(orient_image(image,6),8).size,(1200,800))


if __name__=='__main__':unittest.main()
