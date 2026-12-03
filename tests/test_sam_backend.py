"""Adapter tests: preserve confidence, instance ordering and clean cache state."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from sam_backend import MedMLXProcessor,local_encoder_resolution,build_processors

class BackendTests(unittest.TestCase):
    def test_resolution_validation(self):
        for value in (336,504,672,756,1008):
            self.assertEqual(local_encoder_resolution(str(value)),value)
        for value in (0,320,512,1024,'bad'):
            with self.assertRaises(ValueError):local_encoder_resolution(value)

    def test_reset_only_prompt_state(self):
        features=object()
        state={'original_width':20,'original_height':10,'backbone_out':{'vision':features,'language_features':1,'language_mask':2},'geometric_prompt':1,'masks':2,'scores':3,'mask_logits':4}
        MedMLXProcessor.reset_all_prompts(state)
        self.assertEqual(state,{'original_width':20,'original_height':10,'backbone_out':{'vision':features}})

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):build_processors('unknown')

    @unittest.skipUnless(importlib.util.find_spec('sam3_mlx'),'MedMLX dependencies not installed')
    def test_raw_adapter_preserves_probability_and_filtering(self):
        import mlx.core as mx
        from sam3_mlx.model.sam3_image_processor import _presence_weighted_scores
        class Fake:
            def set_text_prompt(self,prompt,state,run_grounding=True):
                assert not run_grounding
            def predict_raw(self,state):
                return {'pred_logits':mx.array([[[5.],[-5.],[2.]]]),
                        'presence_logit_dec':mx.array([[5.]]),
                        'pred_masks':mx.array([[[[2.,-2.],[1.,-1.]],[[0.,0.],[0.,0.]],[[0.,1.],[-1.,-2.]]]])}
        p=MedMLXProcessor.__new__(MedMLXProcessor)
        p.processor=Fake();p.confidence_threshold=.35
        state={'original_height':4,'original_width':6,'backbone_out':{}}
        result=p.set_text_prompt('fixture',state)
        probs=np.asarray(result['mask_logits']);mask=np.asarray(result['masks']);scores=np.asarray(result['scores'])
        self.assertEqual(probs.shape,(2,1,4,6))
        np.testing.assert_array_equal(mask,probs>.5)
        np.testing.assert_allclose(scores,np.asarray(_presence_weighted_scores(p.processor.predict_raw(state)))[0,[0,2]])
        self.assertTrue(np.all((probs>=0)&(probs<=1)))
        self.assertTrue(np.any((probs>0)&(probs<1)))
        p.confidence_threshold=1.
        result=p.set_text_prompt('missing',state)
        self.assertEqual(result['mask_logits'].shape,(0,1,4,6))
        self.assertEqual(result['scores'].shape,(0,))

if __name__=='__main__':unittest.main()
