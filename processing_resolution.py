"""Resolution settings for HD segmentation and matting."""
import re

MIN_RESOLUTION = 20
MAX_RESOLUTION = 100


def parse_resolution(value):
    """Accept only whole percentages in the supported range."""
    value = str(value).strip()
    if not re.fullmatch(r'[0-9]{2,3}', value):
        raise ValueError('Processing resolution must be an integer from 20 to 100')
    percent = int(value)
    if not MIN_RESOLUTION <= percent <= MAX_RESOLUTION:
        raise ValueError('Processing resolution must be between 20 and 100')
    return percent


def request_resolution(parts, quality):
    """Old jobs have no ninth field; non-HD modes retain their normal sizing."""
    percent = parse_resolution(parts[8]) if len(parts) >= 9 and parts[8].strip() else 100
    return percent if quality == 'hd' else 100


def scaled_size(native_size, percent):
    percent = parse_resolution(percent)
    return tuple(max(1, (int(d)*percent+50)//100) for d in native_size)


def resize_processing(image, native_size, percent):
    from PIL import Image
    target = scaled_size(native_size, percent)
    if image.size == target:
        return image
    if target[0] > image.width or target[1] > image.height:
        raise ValueError('Processing image would require upsampling the input')
    return image.resize(target, Image.Resampling.LANCZOS)
