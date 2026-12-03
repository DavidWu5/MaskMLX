"""Native Core AI SAM 3 Lite bridge for the experimental local crop backend."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
from scipy.special import expit


class AppleSAM3Runner:
    resolution = 336

    def __init__(self, root, *, executable=None, model=None, log_dir=None):
        root = Path(root)
        self.executable = Path(executable or os.environ.get('MASKMLX_APPLE_SAM_RUNNER',
                               root/'research/sam3-lite-runner/.build/release/sam3-lite-runner')).resolve()
        self.model = Path(model or os.environ.get('MASKMLX_APPLE_SAM_MODEL',
                          root/'models/sam3_lite_336_w4_static')).resolve()
        self.log_dir = Path(log_dir or root/'run')
        self.proc = None
        self.tmp = None
        self.selector = None
        self.log = None
        self.buffer = bytearray()
        self.last_seconds = 0.
        self.last_timing = {}
        self.scope = None
        if not self.executable.is_file() or not os.access(self.executable,os.X_OK):
            raise FileNotFoundError(f'Apple SAM 3 Lite runner is missing: {self.executable}')
        if not (self.model/'metadata.json').is_file():
            raise FileNotFoundError(f'Apple SAM 3 Lite bundle is missing: {self.model}')

    def start(self, check_active=lambda:None):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.close()
        self.log_dir.mkdir(parents=True,exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='maskmlx-apple-sam-')
        self.log = (self.log_dir/'apple-sam3.log').open('ab')
        try:
            self.proc = subprocess.Popen([str(self.executable),str(self.model)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,bufsize=0)
            self.selector = selectors.DefaultSelector()
            self.selector.register(self.proc.stdout,selectors.EVENT_READ)
            self._response('ready',300,check_active)
        except BaseException:
            self.close()
            raise

    def _response(self, expected, timeout, check_active):
        deadline=time.monotonic()+timeout
        while True:
            check_active()
            while b'\n' in self.buffer:
                line,_,rest=self.buffer.partition(b'\n')
                self.buffer=bytearray(rest)
                try:
                    result=json.loads(line)
                except (UnicodeDecodeError,json.JSONDecodeError):
                    if self.log: self.log.write(line+b'\n');self.log.flush()
                    continue
                if not isinstance(result,dict) or 'status' not in result:
                    continue
                if result['status']!=expected:
                    raise RuntimeError('Apple SAM 3 Lite: '+str(result.get('message',result['status'])))
                return result
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError('Apple SAM 3 Lite did not respond')
            if self.selector.select(min(.15,remaining)):
                chunk=os.read(self.proc.stdout.fileno(),65536)
                if not chunk:
                    raise RuntimeError('Apple SAM 3 Lite runner exited; see apple-sam3.log')
                self.buffer.extend(chunk)
                if len(self.buffer)>2*1024**2:
                    raise RuntimeError('Oversized native runner response')

    def set_scope(self,scope):
        self.scope=hashlib.sha256(repr(scope).encode()).hexdigest()

    def infer(self,crop,prompt,check_active=lambda:None):
        self.start(check_active)
        folder=Path(self.tmp.name)
        image=folder/'crop.png';logits=folder/'logits.bin'
        logits.unlink(missing_ok=True)
        try:
            check_active()
            rgb=crop.convert('RGB')
            key=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            rgb.save(image,compress_level=0)
            data=json.dumps(dict(image=str(image),prompt=prompt,output=str(logits),imageKey=key,scope=self.scope)).encode()+b'\n'
            self.proc.stdin.write(data)
            response=self._response('ok',90,check_active)
            shape=tuple(response['shape'])
            scores=np.asarray(response['scores'],dtype=np.float32)
            if (len(shape)!=3 or any(type(d) is not int for d in shape)
                    or not 0<=shape[0]<=300 or not all(0<d<=1008 for d in shape[1:])
                    or scores.shape!=(shape[0],) or not np.isfinite(scores).all()
                    or not np.all((scores>=0)&(scores<=1))):
                raise ValueError('Invalid Apple SAM score or mask dimensions')
            expected=4*shape[0]*shape[1]*shape[2]
            if logits.stat().st_size!=expected:
                raise ValueError('Invalid native logit payload size')
            raw=np.fromfile(logits,dtype='<f4').reshape(shape)
            if not np.isfinite(raw).all():
                raise ValueError('Non-finite Apple SAM mask logits')
            self.last_seconds=float(response['seconds'])
            self.last_timing=response.get('timing') or {}
            # Match the MedMLX contract: resize logits, then sigmoid. No binary
            # masks or semantic-head probabilities substitute for instance maps.
            result=[(expit(np.asarray(Image.fromarray(m).resize(crop.size,Image.Resampling.BILINEAR))),float(s))
                    for m,s in zip(raw,scores)]
            check_active()
            return result
        except BaseException:
            # A cancelled request must not leave a stale response in the next job.
            self.close()
            raise
        finally:
            image.unlink(missing_ok=True);logits.unlink(missing_ok=True)

    def close(self):
        if self.selector is not None:
            self.selector.close();self.selector=None
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                try:self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:self.proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
            if not self.proc.stdin.closed:self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc=None
        if self.log is not None:self.log.close();self.log=None
        if self.tmp is not None:self.tmp.cleanup();self.tmp=None
        self.buffer.clear()
