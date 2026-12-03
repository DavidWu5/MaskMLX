"""Semantic membership evidence, distinct from physical alpha."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SemanticEvidence:
    global_probability: np.ndarray
    local_probability: np.ndarray
    coverage: np.ndarray
    conflict: np.ndarray

    def inverted(self):
        return SemanticEvidence(1-self.global_probability,1-self.local_probability,
                                self.coverage,self.conflict)


def combine_union(global_maps, local_maps):
    """Union of requested concepts; missing crop evidence keeps the global value.

    Conflict from an individual concept matters only where another concept
    does not already confidently select the same pixel.
    """
    g=np.maximum.reduce(list(global_maps.values())).astype(np.float32)
    effective=[];coverage=np.zeros(g.shape,bool);conflict=np.zeros(g.shape,bool)
    for term,prob in global_maps.items():
        item=local_maps.get(term)
        if item is None:
            effective.append(prob)
            continue
        valid=item['coverage']
        coverage|=valid
        effective.append(np.where(valid,item['probability'],prob))
        others=[v for k,v in global_maps.items() if k!=term]
        relevant=np.maximum.reduce(others)<.9 if others else True
        conflict|=item['conflict']&valid&relevant
    local=np.maximum.reduce(effective).astype(np.float32)
    return SemanticEvidence(g,local,coverage,conflict)
