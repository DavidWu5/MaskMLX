"""Model-free tests of adaptive local segmentation, alignment and fusion."""
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from local_segmentation import Crop, plan_crops, source_crop, anchored_prediction, refine_local


class LocalSegmentationTests(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((640,640),bool)
        self.mask[160:480,160:480]=True
        self.prob=np.where(self.mask,.8,.2).astype(np.float32)
        self.source=Image.new('RGB',(1280,1280))

    def test_planner_is_bounded_deterministic_and_multiscale(self):
        crops=plan_crops(self.mask,self.prob,6)
        self.assertEqual(crops,plan_crops(self.mask,self.prob,6))
        self.assertEqual(len(crops),len({c.box for c in crops}))
        self.assertLessEqual(len(crops),6)
        self.assertEqual({c.scale for c in crops},{.55,.33})
        for crop in crops:
            x,y,r,b=crop.box
            self.assertTrue(0<=x<r<=640 and 0<=y<b<=640)
            patch=self.mask[y:b,x:r]
            self.assertTrue(patch.any() and not patch.all())
        self.assertEqual(plan_crops(self.mask,self.prob,0),[])
        self.assertEqual(plan_crops(np.ones_like(self.mask),self.prob),[])
        self.assertEqual(plan_crops(np.zeros_like(self.mask),self.prob),[])
        self.assertEqual(plan_crops(self.mask[:100,:100],self.prob[:100,:100]),[])

    def test_crop_coordinates_map_to_native_source(self):
        image=np.zeros((200,400,3),np.uint8)
        image[40:120,100:300]=[30,80,200]
        crop=source_crop(Image.fromarray(image),(25,10,75,30),(100,50))
        self.assertEqual(crop.size,(200,80))
        self.assertTrue(np.all(np.asarray(crop)==[30,80,200]))

    def test_unanchored_and_low_score_instances_are_rejected(self):
        anchor=np.zeros((80,80),bool);anchor[10:40,10:40]=True
        unrelated=np.zeros((80,80),np.float32);unrelated[50:70,50:70]=.9
        local=anchor.astype(np.float32)
        result,score=anchored_prediction([(unrelated,.99),(local,.4)],anchor,(80,80))
        self.assertIsNone(result);self.assertEqual(score,0)
        result,score=anchored_prediction([(unrelated,.99),(local,.9)],anchor,(80,80))
        np.testing.assert_array_equal(result,local)
        self.assertEqual(score,.9)

    def test_local_prediction_can_correct_uncertain_boundary(self):
        # The fake model sees the same spatial area at double source resolution.
        crop=Crop((100,100,500,500),.55)
        anchor=self.mask[100:500,100:500]
        local=np.where(anchor,.85,.15).astype(np.float32)
        local[150:250,50:60]=.85  # recover ten pixels outside the initial mask
        local[150:250,60:65]=.15  # remove five falsely included pixels
        with patch('local_segmentation.plan_crops',return_value=[crop]):
            result,prob,stats=refine_local(self.source,self.mask,self.prob,lambda _: [(local,.95)])
        self.assertEqual(stats['accepted'],1)
        self.assertGreater(stats['added'],0)
        self.assertGreater(stats['removed'],0)
        self.assertTrue(result[300,155])
        self.assertFalse(result[300,162])
        self.assertTrue(result[320,320])
        self.assertFalse(result[50,50])
        np.testing.assert_array_equal(result,prob>.5)

    def test_unmatched_result_preserves_original(self):
        result,prob,stats=refine_local(self.source,self.mask,self.prob,lambda _:[],budget=2)
        self.assertGreater(stats['planned'],0)
        self.assertEqual(stats['accepted'],0)
        np.testing.assert_array_equal(result,self.mask)
        np.testing.assert_array_equal(prob,self.prob)

    def test_crop_miss_cannot_erase_an_unmatched_component(self):
        mask=self.mask.copy()
        mask[110:140,210:240]=True
        prob=np.where(mask,.7,.3).astype(np.float32)
        crop=Crop((80,80,560,560),.55)
        local=np.where(self.mask[80:560,80:560],.9,.1).astype(np.float32)
        with patch('local_segmentation.plan_crops',return_value=[crop]):
            result,_,_=refine_local(self.source,mask,prob,lambda _: [(local,.99)])
        self.assertTrue(result[125,225])

    def test_strong_global_label_needs_two_crops_to_reverse(self):
        crop=Crop((100,100,500,500),.55)
        local=np.where(self.mask[100:500,100:500],.85,.15).astype(np.float32)
        local[150:250,50:60]=.85
        prob=np.where(self.mask,.99,.01).astype(np.float32)
        with patch('local_segmentation.plan_crops',return_value=[crop]):
            result,_,_=refine_local(self.source,self.mask,prob,lambda _: [(local,.95)])
        self.assertFalse(result[300,155])
        # Independent overlapping crops agree on the same correction.
        second=Crop((90,100,490,500),.33)
        local2=np.where(self.mask[100:500,90:490],.85,.15).astype(np.float32)
        local2[150:250,60:70]=.85
        outputs=iter([[(local,.95)],[(local2,.95)]])
        with patch('local_segmentation.plan_crops',return_value=[crop,second]):
            result,_,_=refine_local(self.source,self.mask,prob,lambda _:next(outputs))
        self.assertTrue(result[300,155])

    def test_cancel_between_crops(self):
        from match_selection import SelectionCancelled
        calls=[]
        def check():
            if calls: raise SelectionCancelled('cancelled')
        def infer(_):
            calls.append(1)
            return []
        with self.assertRaises(SelectionCancelled):
            refine_local(self.source,self.mask,self.prob,infer,budget=6,check_active=check)
        self.assertEqual(len(calls),1)


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((640,640),bool)
        self.mask[160:480,160:480]=True
        self.prob=np.where(self.mask,.8,.2).astype(np.float32)
        self.source=Image.fromarray(self.mask.astype(np.uint8)*255).convert('RGB')
        self.crops=[Crop((80,80,560,560),.55),Crop((90,90,550,550),.55),Crop((100,100,540,540),.33)]
        self.calls=0

    def infer(self,image):
        self.calls+=1
        return [(np.where(np.asarray(image)[...,0]>127,.9,.1).astype(np.float32),.95)]

    def test_redundant_agreeing_crops_stop_after_both_scales(self):
        with patch('local_segmentation.plan_crops',return_value=self.crops):
            mask,prob,stats=refine_local(self.source,self.mask,self.prob,self.infer)
            full,full_prob,full_stats=refine_local(self.source,self.mask,self.prob,self.infer,progressive=False)
        self.assertEqual(stats['executed'],2)
        self.assertEqual(stats['stop'],'converged')
        self.assertEqual(full_stats['executed'],3)
        np.testing.assert_array_equal(mask,full)
        np.testing.assert_array_equal(mask,self.mask)
        np.testing.assert_allclose(prob,full_prob,atol=1e-6)

    def test_redundant_unmatched_crops_stop_but_preserve_mask(self):
        with patch('local_segmentation.plan_crops',return_value=self.crops):
            mask,prob,stats=refine_local(self.source,self.mask,self.prob,lambda _:[])
        self.assertEqual(stats['executed'],2)
        self.assertEqual(stats['stop'],'redundant-unmatched')
        np.testing.assert_array_equal(mask,self.mask)
        np.testing.assert_array_equal(prob,self.prob)

    def test_unexplored_boundary_continues_after_failed_crops(self):
        mask=np.zeros((640,640),bool);mask[120:240,120:240]=True;mask[400:520,400:520]=True
        prob=np.where(mask,.8,.2).astype(np.float32)
        source=Image.fromarray(mask.astype(np.uint8)*255).convert('RGB')
        crops=[Crop((40,40,300,300),.55),Crop((340,340,600,600),.55),Crop((60,60,280,280),.33)]
        calls=[]
        def infer(image):
            calls.append(1)
            return [] if len(calls)<3 else self.infer(image)
        with patch('local_segmentation.plan_crops',return_value=crops):
            _,_,stats=refine_local(source,mask,prob,infer)
        self.assertEqual(stats['executed'],3)
        self.assertEqual(stats['accepted'],1)
        self.assertEqual(stats['stop'],'budget')

    def test_disagreement_earns_full_budget(self):
        def infer(image):
            prob=np.where(np.asarray(image)[...,0]>127,.9,.1).astype(np.float32)
            # remove a strip from every left-side boundary prediction
            for y in range(prob.shape[0]):
                xs=np.flatnonzero(prob[y]>.5)
                if len(xs):prob[y,xs[:15]]=.1
            return [(prob,.95)]
        with patch('local_segmentation.plan_crops',return_value=self.crops):
            _,_,stats=refine_local(self.source,self.mask,self.prob,infer)
        self.assertEqual(stats['executed'],3)
        self.assertEqual(stats['stop'],'budget')


if __name__=='__main__':
    unittest.main()
