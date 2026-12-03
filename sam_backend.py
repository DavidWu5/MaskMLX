"""SAM backend adapter. Preserve instance scores and FP32 mask probabilities."""
import os
import time

SAM_REPO = 'mlx-community/sam3-image'
SAM_REVISION = 'b72a14d8127e17e6f2a3d2e075bbbf4307ba146e'
SUPPORTED_LOCAL_RESOLUTIONS = (336, 504, 672, 756, 1008)


def local_encoder_resolution(value):
    value = int(value)
    if value not in SUPPORTED_LOCAL_RESOLUTIONS:
        raise ValueError(f'Local SAM resolution must be one of {SUPPORTED_LOCAL_RESOLUTIONS}')
    return value


class MedMLXProcessor:
    """Adapt MedMLX 0.4.2's raw prediction API to MaskMLX's in-memory contract.

    The upstream public predict() returns binary masks; matting needs the
    probabilities, so use the exact upstream score/filter convention and resize
    retained mask logits before sigmoid, without rerunning the detector.
    """
    def __init__(self, model, resolution=1008, confidence_threshold=.35):
        from sam3_mlx.model.sam3_image_processor import Sam3Processor
        self.processor = Sam3Processor(model, resolution=resolution,
                                        confidence_threshold=confidence_threshold)
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold

    def set_image(self, image):
        start = time.perf_counter()
        state = self.processor.set_image(image)
        print(f'MedMLX backbone {self.resolution}: {time.perf_counter()-start:.3f}s', flush=True)
        return state

    @staticmethod
    def reset_all_prompts(state):
        backbone = state.get('backbone_out', {})
        for key in ('language_features', 'language_mask', 'language_embeds'):
            backbone.pop(key, None)
        for key in ('geometric_prompt','boxes','scores','masks','mask_logits','semantic_seg','labels'):
            state.pop(key, None)

    def set_text_prompt(self, prompt, state):
        import mlx.core as mx
        from sam3_mlx.model.sam3_image_processor import _presence_weighted_scores, _score_keep_indices
        from sam3_mlx.model.data_misc import interpolate
        self.processor.set_text_prompt(prompt, state, run_grounding=False)
        raw = self.processor.predict_raw(state)
        if not bool(mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in raw.values()])).item()):
            raise ValueError('SAM 3 returned non-finite predictions')
        scores = _presence_weighted_scores(raw)[0]
        keep = _score_keep_indices(scores, self.confidence_threshold)
        scores = scores[keep]
        h, w = state['original_height'], state['original_width']
        logits = raw['pred_masks'][0][keep]
        count = int(keep.shape[0])
        # Bound the temporary FP32 interpolation payload, as upstream does.
        group = max(1, 64 * 1024**2 // (4*h*w))
        parts = []
        for start in range(0,count,group):
            p = mx.sigmoid(interpolate(logits[start:start+group,None].astype(mx.float32),size=(h,w)))
            mx.eval(p)
            parts.append(p)
        prob = mx.concatenate(parts,axis=0) if parts else mx.zeros((0,1,h,w),dtype=mx.float32)
        masks = prob > .5
        mx.eval(masks,scores,prob)
        state.update(scores=scores,masks=masks,mask_logits=prob)
        return state


def build_processors(backend=None, *, local_resolution=None):
    """One shared model, independent global and local processor states."""
    backend = backend or os.environ.get('MASKMLX_SAM_BACKEND','medmlx')
    if backend == 'legacy':
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        model = build_sam3_image_model()
        processor = Sam3Processor(model,confidence_threshold=.35)
        return processor,processor,'legacy'
    if backend != 'medmlx':
        raise ValueError('MASKMLX_SAM_BACKEND must be legacy or medmlx')
    from huggingface_hub import hf_hub_download
    from sam3_mlx.model_builder import build_sam3_image_model
    from importlib.metadata import version
    if version('sam3-mlx') != '0.4.2':
        raise RuntimeError('MaskMLX requires sam3-mlx==0.4.2 for the raw prediction adapter')
    precision = os.environ.get('MASKMLX_SAM_PRECISION','bf16')
    if precision not in ('bf16','fp32'):
        raise ValueError('MASKMLX_SAM_PRECISION must be bf16 or fp32')
    resolution = local_encoder_resolution(local_resolution if local_resolution is not None else os.environ.get('MASKMLX_LOCAL_SAM_RESOLUTION','756'))
    path = hf_hub_download(SAM_REPO,'model.safetensors',revision=SAM_REVISION)
    model = build_sam3_image_model(checkpoint_path=path,precision=precision,compile=os.environ.get('MASKMLX_SAM_COMPILE','0')=='1')
    return (MedMLXProcessor(model,1008), MedMLXProcessor(model,resolution),
            f'medmlx-{precision}-global1008-local{resolution}')
