"""Local color affinity to provisional foreground/background anchors."""
import numpy as np
from scipy import ndimage as ndi
from .features import mixture


def nearest_colors(rgb,seed):
    idx=ndi.distance_transform_edt(~seed,return_distances=False,return_indices=True)
    return rgb[idx[0],idx[1]]


def affinities(rgb,fg_seed,bg_seed):
    smooth=ndi.gaussian_filter(rgb,(1.2,1.2,0))
    fg=nearest_colors(smooth,fg_seed)
    bg=nearest_colors(smooth,bg_seed)
    f=np.sum((rgb-fg)**2,axis=2);b=np.sum((rgb-bg)**2,axis=2)
    affinity=b/np.maximum(f+b,1e-6)
    fraction,contrast,error,energy=mixture(rgb,fg,bg)
    coherent=(contrast>.018)&(error<.012)&(fraction>.04)&(fraction<.96)
    texture=np.sqrt(np.mean((rgb-smooth)**2,axis=2))
    return affinity,coherent,texture


def ridge_affinity(rgb,fg_seed):
    smooth=ndi.gaussian_filter(rgb,(1.2,1.2,0))
    fg=nearest_colors(smooth,fg_seed)
    bg=ndi.gaussian_filter(rgb,(7,7,0))
    mix,contrast,error,energy=mixture(rgb,fg,bg)
    good=(contrast>.008)&(mix>.025)&(error<.75*energy)
    # This is evidence for a color mixture, not an opacity prediction.
    return good,np.clip(mix,0,1)
