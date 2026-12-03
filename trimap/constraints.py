"""Classification and alpha constraints for the evidence-driven trimap."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def classify(mask,uncertainty,threshold=.45):
    tri=np.where(mask,255,0).astype(np.uint8)
    tri[uncertainty>=threshold]=128
    # Retain one semantic anchor per connected component, even for tiny
    # objects that otherwise become entirely unknown.
    for label,binary in ((255,mask),(0,~mask)):
        labels,n=ndi.label(binary)
        for i,sl in enumerate(ndi.find_objects(labels),1):
            if sl is None:continue
            component=labels[sl]==i
            if not np.any((tri[sl]==label)&component):
                # Choose least uncertain pixel deterministically.
                u=np.where(component,uncertainty[sl],np.inf)
                coord=np.unravel_index(np.argmin(u),u.shape)
                tri[sl][coord]=label
    return tri


def constrain_alpha(alpha,trimap,binary,structure_support=None):
    """Reject unsupported low-amplitude halos outside the semantic boundary.
    Hard labels are immutable; stronger changes in image-supported unknown
    areas remain possible. No global feathering or sharpening.
    """
    out=np.array(alpha,dtype=np.uint8,copy=True)
    m=np.asarray(Image.fromarray(np.asarray(binary,dtype=np.uint8)*255).resize((out.shape[1],out.shape[0]),Image.Resampling.NEAREST))>0
    unknown=trimap==128
    # A small continuous dead-zone removes weak spill without clipping real
    # high-opacity recovered structures. Preserve partial alpha elsewhere.
    ext=unknown&~m; interior=unknown&m
    if structure_support is not None:
        if structure_support.shape!=out.shape:raise ValueError('Invalid structural support dimensions')
        # Preserve partial opacity on supported structures, not on their
        # surrounding unknown halo. All hard trimap labels remain immutable.
        ext &= ~structure_support
    v=out[ext].astype(np.float32)
    out[ext]=np.rint(np.clip((v-12)*255/243,0,255)).astype(np.uint8)
    v=out[interior].astype(np.float32)
    out[interior]=np.rint(255-np.clip((243-v)*255/243,0,255)).astype(np.uint8)
    out[trimap==0]=0;out[trimap==255]=255
    return out
