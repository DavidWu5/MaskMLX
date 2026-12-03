"""Tests for prompt-independent crop feature reuse and memory limits."""
import unittest
import numpy as np
from PIL import Image
from crop_cache import CropEmbeddingCache, feature_bytes


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.a=Image.new('RGB',(4,4),'red')
        self.b=Image.new('RGB',(4,4),'blue')
        self.c=Image.new('RGB',(4,4),'green')

    def encode(self,image):
        self.calls.append(image.tobytes())
        a=np.zeros((16,),np.float32)
        return {'original_width':image.width,'original_height':image.height,
                'backbone_out':{'fpn':[a],'nested':{'shared':a}}}

    def test_exact_pixels_dimensions_and_prompt_isolation(self):
        cache=CropEmbeddingCache()
        state,hit=cache.get(self.a,self.encode)
        self.assertFalse(hit)
        # Simulate the processor's mutable language and feature containers.
        state['backbone_out']['language_features']='prompt A'
        state['backbone_out']['fpn'].clear()
        state['backbone_out']['nested']['extra']='temporary'
        state['masks']='old result'
        reused,hit=cache.get(self.a.copy(),self.encode)
        self.assertTrue(hit)
        self.assertNotIn('masks',reused)
        self.assertNotIn('language_features',reused['backbone_out'])
        self.assertEqual(len(reused['backbone_out']['fpn']),1)
        self.assertNotIn('extra',reused['backbone_out']['nested'])
        self.assertEqual(cache.bytes,64)
        changed=self.a.copy();changed.putpixel((0,0),(254,0,0))
        self.assertFalse(cache.get(changed,self.encode)[1])
        self.assertFalse(cache.get(self.a.resize((2,8)),self.encode)[1])
        self.assertEqual(len(self.calls),3)

    def test_lru_eviction_and_limit(self):
        cache=CropEmbeddingCache(max_bytes=128,max_entries=10)
        cache.get(self.a,self.encode);cache.get(self.b,self.encode)
        self.assertTrue(cache.get(self.a,self.encode)[1])
        cache.get(self.c,self.encode)
        self.assertEqual(cache.bytes,128)
        self.assertEqual(cache.evictions,1)
        self.assertTrue(cache.get(self.a,self.encode)[1])
        self.assertFalse(cache.get(self.b,self.encode)[1])
        self.assertLessEqual(cache.bytes,cache.max_bytes)

    def test_entry_limit_and_oversized_embedding(self):
        cache=CropEmbeddingCache(max_entries=1)
        cache.get(self.a,self.encode);cache.get(self.b,self.encode)
        self.assertEqual(len(cache.entries),1)
        self.assertFalse(cache.get(self.a,self.encode)[1])
        cache=CropEmbeddingCache(max_bytes=63)
        cache.get(self.a,self.encode)
        self.assertEqual(cache.bytes,0)
        self.assertFalse(cache.get(self.a,self.encode)[1])

    def test_photo_scope_and_disabled_cache(self):
        cache=CropEmbeddingCache()
        cache.set_scope(('photo-a',1));cache.get(self.a,self.encode)
        cache.set_scope(('photo-a',1))
        self.assertTrue(cache.get(self.a,self.encode)[1])
        cache.set_scope(('photo-a',6))
        self.assertEqual(cache.bytes,0)
        self.assertFalse(cache.get(self.a,self.encode)[1])
        cache.set_scope(('photo-b',6))
        self.assertFalse(cache.get(self.a,self.encode)[1])
        cache=CropEmbeddingCache(max_bytes=0)
        cache.get(self.a,self.encode)
        self.assertFalse(cache.get(self.a,self.encode)[1])
        self.assertEqual(cache.bytes,0)

    def test_failed_encoding_is_not_cached(self):
        cache=CropEmbeddingCache()
        def fail(_): raise RuntimeError('encoding failed')
        with self.assertRaises(RuntimeError):cache.get(self.a,fail)
        self.assertEqual(cache.bytes,0)
        self.assertFalse(cache.get(self.a,self.encode)[1])


if __name__=='__main__': unittest.main()
