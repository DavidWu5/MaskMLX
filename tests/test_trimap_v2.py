import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
from local_segmentation import refine_local,Crop
from trimap import generate,combine_union,SemanticEvidence
from trimap.propagation import competing_costs
from trimap.constraints import classify


class EvidenceTests(unittest.TestCase):
    def test_missing_crop_is_not_negative_evidence(self):
        p=np.array([[.95,.1]],np.float32)
        local={'probability':np.zeros_like(p),'coverage':np.array([[False,True]]),'conflict':np.array([[True,False]])}
        e=combine_union({'object':p},{'object':local})
        self.assertAlmostEqual(float(e.local_probability[0,0]),.95)
        self.assertFalse(e.conflict[0,0])
        self.assertFalse(e.coverage[0,0])
        self.assertTrue(e.coverage[0,1])

    def test_union_of_concepts_respects_confident_other_selection(self):
        p=np.array([[.95,.1]],np.float32)
        local={'probability':np.zeros_like(p),'coverage':np.ones_like(p,bool),'conflict':np.ones_like(p,bool)}
        e=combine_union({'a':p,'b':p.copy()},{'a':local})
        self.assertAlmostEqual(float(e.local_probability[0,0]),.95)
        self.assertFalse(e.conflict[0,0])

    def test_raw_disagreement_is_exposed_without_changing_fusion(self):
        m=np.zeros((640,640),bool);m[160:480,160:480]=True
        p=np.where(m,.99,.01).astype(np.float32)
        crop=Crop((100,100,500,500),.55)
        local=np.where(m[100:500,100:500],.9,.1).astype(np.float32)
        local[150:250,50:60]=.9
        out={}
        with patch('local_segmentation.plan_crops',return_value=[crop]):
            a,b,_=refine_local(Image.new('RGB',(640,640)),m,p,lambda _: [(local,.95)],evidence=out)
        self.assertFalse(a[300,155])
        self.assertTrue(out['coverage'][300,155])
        self.assertTrue(out['conflict'][300,155])
        self.assertGreater(out['probability'][300,155],.5)


class TrimapV2Tests(unittest.TestCase):
    def fixture(self,light=False):
        n=768
        fg,bg=(225,30) if light else (30,225)
        im=Image.new('RGB',(n,n),(bg,)*3)
        d=ImageDraw.Draw(im)
        d.rectangle((250,300,500,550),fill=(fg,)*3)
        d.line((350,300,350,282),fill=(fg,)*3,width=2)
        d.line((400,280,420,280),fill=(fg,)*3,width=2)
        m=np.zeros((n,n),bool);m[300:551,250:501]=True
        return im,m

    def test_geodesic_competing_costs(self):
        rgb=np.zeros((3,7,3),np.float32);rgb[:,4:]=1
        fg=np.zeros((3,7),bool);fg[:,0]=True
        bg=np.zeros_like(fg);bg[:,-1]=True
        dom=~(fg|bg);aff=np.where(rgb[...,0]==0,.95,.05)
        f,b=competing_costs(dom,fg,bg,rgb,aff)
        self.assertLess(f[1,2],b[1,2])
        self.assertGreater(f[1,5],b[1,5])
        self.assertTrue(np.isinf(f[0,0]))

    def test_thin_structures_both_polarities(self):
        for light in (True,False):
            with self.subTest(light=light):
                im,m=self.fixture(light)
                tri,support,stats=generate(im,m,m.astype(np.float32))
                self.assertEqual(tri[400,400],255)
                self.assertEqual(tri[100,100],0)
                self.assertTrue((tri[286:298,349:352]==128).any())
                self.assertEqual(tri[280,410],0)
                self.assertTrue(np.all(tri[support]==128))
                self.assertTrue(stats['guide_geodesic'])

    def test_disagreement_releases_global_local_conflict(self):
        im,m=self.fixture()
        g=m.astype(np.float32);l=g.copy();l[300:308,330:370]=0
        conflict=g!=l
        e=SemanticEvidence(g,l,np.ones_like(m),conflict)
        tri,_,_=generate(im,m,g,e)
        self.assertTrue(np.all(tri[302:307,335:365]==128))

    def test_empty_full_and_tiny_component(self):
        im=Image.new('RGB',(48,48),'gray')
        for val in (False,True):
            m=np.full((48,48),val)
            tri,support,_=generate(im,m)
            self.assertTrue(np.all(tri==255*val));self.assertFalse(support.any())
        m=np.zeros((48,48),bool);m[1,1]=True
        tri,_,_=generate(im,m)
        self.assertEqual(tri[1,1],255)

    def test_protected_selection_in_both_polarities(self):
        from trimap.constraints import constrain_alpha
        from tiled_matte import TiledMatte
        im,m=self.fixture()
        p=m.astype(np.float32)
        for label in (0,255):
            with self.subTest(label=label):
                tri,support,stats=generate(im,m,p,protected_label=label)
                protected=m if label==255 else ~m
                self.assertTrue(np.all(tri[protected]==label))
                self.assertTrue((tri==128).any())
                self.assertTrue(np.all(tri[support]==128))
                alpha=constrain_alpha(np.full(m.shape,128,np.uint8),tri,m,support)
                self.assertTrue(np.all(alpha[protected]==label))
                model=TiledMatte.__new__(TiledMatte)
                model.report=lambda _:None
                model.device='test'
                model.predict=lambda image,t: np.full(t.shape,.6,np.float32)
                result=np.asarray(model.refine(im,m,p,protected_label=label))
                self.assertTrue(np.all(result[protected]==label))

    def test_wrong_shape_rejected(self):
        im,m=self.fixture()
        with self.assertRaises(ValueError):
            generate(im,m,np.zeros((3,3),np.float32))

    def test_cancel(self):
        im,m=self.fixture()
        def stop():raise InterruptedError
        with self.assertRaises(InterruptedError):
            generate(im,m,check_active=stop)


if __name__=='__main__':unittest.main()
