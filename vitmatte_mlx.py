"""Native MLX inference for the Hugging Face ViTMatte Small checkpoint.
Architecture follows ViTMatte and ViTDet (Apache-2.0, HUST-VL, Meta and Hugging Face).
No PyTorch execution; original safetensors loaded directly.
"""
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from functools import lru_cache
from huggingface_hub import hf_hub_download

@lru_cache(maxsize=64)
def interp_matrix(old,new,cubic=False):
    p=(np.arange(new,dtype=np.float64)+.5)*old/new-.5
    i=np.arange(old)
    m=np.zeros((new,old),np.float32)
    if cubic:
        a=-.75
        for offset in (-1,0,1,2):
            ix=np.floor(p).astype(int)+offset; d=np.abs(p-ix)
            wt=np.where(d<=1,(a+2)*d**3-(a+3)*d**2+1,np.where(d<2,a*d**3-5*a*d**2+8*a*d-4*a,0))
            np.add.at(m,(np.arange(new),np.clip(ix,0,old-1)),wt)
    else:
        lo=np.floor(p).astype(int); f=p-lo
        np.add.at(m,(np.arange(new),np.clip(lo,0,old-1)),1-f)
        np.add.at(m,(np.arange(new),np.clip(lo+1,0,old-1)),f)
    return mx.array(m)

def resize2(x):
    # PyTorch bilinear align_corners=False, exactly 2x.
    for axis in (1,2):
        n=x.shape[axis]; i=mx.arange(2*n); pos=(i.astype(mx.float32)+.5)*.5-.5
        low=mx.floor(pos).astype(mx.int32); f=(pos-low).astype(x.dtype)
        shape=[1]*4;shape[axis]=2*n;f=f.reshape(shape)
        x=mx.take(x,mx.clip(low,0,n-1),axis=axis)*(1-f)+mx.take(x,mx.clip(low+1,0,n-1),axis=axis)*f
    return x

def prepare(image,trimap):
    rgb=np.asarray(image.convert('RGB'),dtype=np.float32)/255
    tri=np.asarray(trimap,dtype=np.float32)/255
    x=np.concatenate(((rgb-.5)/.5,tri[:,:,None]),axis=-1)
    h,w=x.shape[:2]
    return mx.array(np.pad(x,((0,(-h)%32),(0,(-w)%32),(0,0)))[None])

class ViTMatteMLX:
    def __init__(self,dtype=mx.float32,chunk=512):
        self.dtype=dtype;self.chunk=chunk
        path=hf_hub_download('hustvl/vitmatte-small-composition-1k','model.safetensors',local_files_only=False)
        d=mx.load(path)
        self.w={k:(v.transpose(0,2,3,1) if v.ndim==4 else v).astype(dtype) for k,v in d.items() if not k.endswith('num_batches_tracked')}
        # Fold inference batch normalization into convolution weights.
        for i in range(3):self.fold('decoder.convstream.convs.'+str(i)+'.conv','decoder.convstream.convs.'+str(i)+'.batch_norm')
        for i in range(4):self.fold('decoder.fusion_blocks.'+str(i)+'.conv.conv','decoder.fusion_blocks.'+str(i)+'.conv.batch_norm')
        self.fold('decoder.matting_head.matting_convs.0','decoder.matting_head.matting_convs.1')
        mx.eval(self.w)
    def fold(self,c,b):
        d=self.w
        scale=d[b+'.weight'].astype(mx.float32)*mx.rsqrt(d[b+'.running_var'].astype(mx.float32)+1e-5)
        bias=d.get(c+'.bias',mx.zeros_like(scale)).astype(mx.float32)
        d[c+'.weight']=(d[c+'.weight'].astype(mx.float32)*scale[:,None,None,None]).astype(self.dtype)
        d[c+'.bias']=((bias-d[b+'.running_mean'].astype(mx.float32))*scale+d[b+'.bias'].astype(mx.float32)).astype(self.dtype)
    def conv(self,x,p,stride=1,pad=0):
        z=mx.conv2d(x,self.w[p+'.weight'],stride=stride,padding=pad)
        if p+'.bias' in self.w:z=z+self.w[p+'.bias']
        return z
    def linear(self,x,p):return x@self.w[p+'.weight'].T+self.w[p+'.bias']
    def norm(self,x,p):return mx.fast.layer_norm(x,self.w[p+'.weight'],self.w[p+'.bias'],1e-6)
    def rel(self,p,n):
        r=self.w[p]
        if r.shape[0]!=2*n-1:r=(interp_matrix(r.shape[0],2*n-1)@r.astype(mx.float32)).astype(self.dtype)
        idx=mx.arange(n)[:,None]-mx.arange(n)[None,:]+n-1
        return r[idx]
    def attention(self,x,p):
        b,h,w,c=x.shape;n=h*w
        q,k,v=mx.split(self.linear(x,p+'.qkv').reshape(b,n,3,6,64).transpose(2,0,3,1,4),3,axis=0)
        q=q[0];k=k[0];v=v[0]
        rh=self.rel(p+'.rel_pos_h',h);rw=self.rel(p+'.rel_pos_w',w)
        # Chunk global queries to bound memory for decomposed relative bias.
        result=[]
        for start in range(0,n,self.chunk):
            end=min(n,start+self.chunk); qq=q[:,:,start:end,:]; ids=mx.arange(start,end)
            bh=mx.einsum('bnqd,qkd->bnqk',qq,rh[ids//w])
            bw=mx.einsum('bnqd,qkd->bnqk',qq,rw[ids%w])
            bias=(bh[...,None]+bw[...,None,:]).reshape(b,6,end-start,n)
            z=mx.fast.scaled_dot_product_attention(qq,k,v,scale=.125,mask=bias)
            mx.eval(z);result.append(z)
        return self.linear(mx.concatenate(result,axis=2).transpose(0,2,1,3).reshape(b,h,w,c),p+'.proj')
    def block(self,x,i):
        p='backbone.encoder.layer.'+str(i); z=self.norm(x,p+'.norm1')
        b,h,w,c=z.shape
        if i in (0,1,3,4,6,7,9,10):
            s=14; ph=h+(-h)%s;pw=w+(-w)%s
            z=mx.pad(z,((0,0),(0,ph-h),(0,pw-w),(0,0)))
            z=z.reshape(b,ph//s,s,pw//s,s,c).transpose(0,1,3,2,4,5).reshape(-1,s,s,c)
            z=self.attention(z,p+'.attention')
            z=z.reshape(b,ph//s,pw//s,s,s,c).transpose(0,1,3,2,4,5).reshape(b,ph,pw,c)[:,:h,:w,:]
        else:z=self.attention(z,p+'.attention')
        x=x+z
        z=self.linear(self.norm(x,p+'.norm2'),p+'.mlp.fc1')
        x=x+self.linear(nn.gelu(z),p+'.mlp.fc2')
        if i in (2,5,8,11):
            r=p+'.residual'
            z=nn.gelu(self.norm(self.conv(x,r+'.conv1'),r+'.norm1'))
            z=nn.gelu(self.norm(self.conv(z,r+'.conv2',pad=1),r+'.norm2'))
            x=x+self.norm(self.conv(z,r+'.conv3'),r+'.norm3')
        mx.eval(x)
        return x
    def __call__(self,pixels):
        x=pixels.astype(self.dtype)
        z=self.conv(x,'backbone.embeddings.projection',stride=16)
        h,w=z.shape[1:3]
        pos=self.w['backbone.embeddings.position_embeddings'][:,1:,:].reshape(14,14,384).astype(mx.float32)
        pos=mx.einsum('ij,jkc->ikc',interp_matrix(14,h,True),pos)
        pos=mx.einsum('ij,kjc->kic',interp_matrix(14,w,True),pos)
        z=z+pos[None].astype(self.dtype)
        for i in range(12):z=self.block(z,i)
        details=[x]
        for i in range(3):
            details.append(nn.relu(self.conv(details[-1],f'decoder.convstream.convs.{i}.conv',stride=2,pad=1)))
        for i,detail in enumerate(reversed(details)):
            z=nn.relu(self.conv(mx.concatenate([detail,resize2(z)],axis=-1),f'decoder.fusion_blocks.{i}.conv.conv',pad=1))
            mx.eval(z)
        z=nn.relu(self.conv(z,'decoder.matting_head.matting_convs.0',pad=1))
        return mx.sigmoid(self.conv(z,'decoder.matting_head.matting_convs.3')).astype(mx.float32)
    def predict(self,image,tri):
        z=self(prepare(image,tri))
        mx.eval(z)
        return np.asarray(z[0,:image.height,:image.width,0])
