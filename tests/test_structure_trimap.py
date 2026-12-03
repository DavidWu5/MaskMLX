import unittest
import numpy as np
from PIL import Image,ImageDraw
from trimap import generate
from trimap.constraints import constrain_alpha


class StructureTests(unittest.TestCase):
    def fixture(self,light=False):
        # A plain block with an attached thin line and a detached line of
        # identical appearance. No concept labels are used.
        w=h=1024
        bg,fg=(30,220) if light else (220,30)
        im=Image.new('RGB',(w,h),(bg,)*3)
        d=ImageDraw.Draw(im)
        d.rectangle((350,400,649,649),fill=(fg,)*3)
        d.line((500,400,500,376),fill=(fg,)*3,width=3)
        d.line((550,375,565,375),fill=(fg,)*3,width=3)
        mask=np.zeros((h,w),bool);mask[400:650,350:650]=True
        tri=np.zeros((h,w),np.uint8);tri[396:654,346:654]=128;tri[404:646,354:646]=255
        return im,tri,mask

    def test_both_polarities_and_connectivity(self):
        for light in (False,True):
            with self.subTest(light=light):
                im,tri,mask=self.fixture(light)
                out,support,stats=generate(im,mask,mask.astype(np.float32))
                self.assertGreater(stats['support'],0)
                self.assertTrue(support[385:396,498:503].any())
                self.assertEqual(out[375,555],0)
                self.assertEqual(out[500,500],255)
                self.assertFalse(np.any((out==255)&~mask))
                self.assertTrue(np.all(out[support]==128))
                self.assertFalse(np.any(out[:350]!=tri[:350]))

    def test_no_structure_in_flat_image(self):
        im,tri,mask=self.fixture()
        out,support,stats=generate(Image.new('RGB',im.size,'gray'),mask,mask.astype(np.float32))
        self.assertFalse(np.any((out==128)&(tri==0)))
        self.assertFalse(support.any())

    def test_alpha_preserves_faint_supported_details_and_hard_seeds(self):
        tri=np.array([[0,128,128,255]],np.uint8)
        binary=np.array([[False,False,False,True]])
        support=np.array([[False,True,False,False]])
        out=constrain_alpha(np.full((1,4),8,np.uint8),tri,binary,support)
        np.testing.assert_array_equal(out,[[0,8,0,255]])

    def test_cancel(self):
        im,tri,mask=self.fixture()
        def cancel():raise InterruptedError
        with self.assertRaises(InterruptedError):
            generate(im,mask,check_active=cancel)


if __name__=='__main__':unittest.main()
