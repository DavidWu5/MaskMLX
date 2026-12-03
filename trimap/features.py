"""Multiscale local image evidence; no semantic categories."""
import numpy as np
from scipy import ndimage as ndi


def ridges(rgb):
    gray=rgb @ np.array([.299,.587,.114],np.float32)
    strength=np.zeros(gray.shape,np.float32)
    for sigma in (1.,2.,3.5):
        xx=ndi.gaussian_filter(gray,sigma,order=(0,2))*sigma**2
        yy=ndi.gaussian_filter(gray,sigma,order=(2,0))*sigma**2
        xy=ndi.gaussian_filter(gray,sigma,order=(1,1))*sigma**2
        mid=(xx+yy)*.5
        rad=np.sqrt(((xx-yy)*.5)**2+xy**2)
        a,b=np.abs(mid+rad),np.abs(mid-rad)
        strength=np.maximum(strength,np.maximum(np.maximum(a,b)-1.5*np.minimum(a,b),0))
    return strength


def mixture(rgb,fg,bg):
    delta=fg-bg
    contrast=np.sum(delta*delta,axis=2)
    residual=rgb-bg
    fraction=np.sum(residual*delta,axis=2)/np.maximum(contrast,1e-6)
    error=np.sum((residual-np.clip(fraction,0,1)[...,None]*delta)**2,axis=2)
    return fraction,contrast,error,np.sum(residual*residual,axis=2)
