"""Memory-bounded, prompt-independent SAM crop image feature cache."""
from collections import OrderedDict
import hashlib


def _containers(value):
    """Copy mutable feature containers, not the read-only MLX arrays."""
    if isinstance(value,dict):
        return {k:_containers(v) for k,v in value.items()}
    if isinstance(value,list):
        return [_containers(v) for v in value]
    if isinstance(value,tuple):
        return tuple(_containers(v) for v in value)
    return value


def feature_bytes(value, seen=None):
    """Conservative logical tensor bytes, counting shared objects once."""
    if seen is None:
        seen=set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value,dict):
        return sum(feature_bytes(v,seen) for v in value.values())
    if isinstance(value,(tuple,list)):
        return sum(feature_bytes(v,seen) for v in value)
    return int(getattr(value,'nbytes',0))


class CropEmbeddingCache:
    def __init__(self, max_bytes=1536*1024**2, max_entries=12):
        if max_bytes<0 or max_entries<0:
            raise ValueError('Crop cache limits must be non-negative')
        self.max_bytes=max_bytes
        self.max_entries=max_entries
        self.entries=OrderedDict()
        self.bytes=0
        self.hits=0
        self.misses=0
        self.evictions=0
        self.scope=None

    def set_scope(self, scope):
        """Keep only the currently selected photo/orientation."""
        if scope!=self.scope:
            self.clear()
            self.scope=scope

    def clear(self):
        self.entries.clear()
        self.bytes=0

    def get(self, image, encode):
        """Return an isolated prompt state and whether encoding was reused.

        Hash the exact oriented crop presented to SAM, including dimensions.
        Metadata-only writes retain hits; changes even below global thumbnail
        resolution cannot reuse a stale embedding. No text results are cached.
        """
        if not self.max_bytes or not self.max_entries:
            self.misses+=1
            return encode(image),False
        image=image.convert('RGB') if image.mode!='RGB' else image
        key=(image.size,hashlib.sha256(image.tobytes()).digest())
        if key in self.entries:
            state,size=self.entries.pop(key)
            self.entries[key]=(state,size)
            self.hits+=1
            return _containers(state),True
        self.misses+=1
        # Only the pristine image-only state goes into the cache.
        state=encode(image)
        size=feature_bytes(state)
        if size<=self.max_bytes:
            while self.entries and (len(self.entries)>=self.max_entries or self.bytes+size>self.max_bytes):
                _,(_,removed)=self.entries.popitem(last=False)
                self.bytes-=removed
                self.evictions+=1
            self.entries[key]=(_containers(state),size)
            self.bytes+=size
        return state,False
