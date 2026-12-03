"""Choose among SAM instances before merging masks or refining their edges."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


class SelectionCancelled(Exception):
    pass


def pick_instances(image, instances, helper, run_dir, check_active):
    """Return selected indices, or None for the original all-matches result."""
    if len(instances) < 2:
        return None
    with tempfile.TemporaryDirectory(dir=run_dir, prefix='matches-') as folder:
        preview = Path(folder)
        image.save(preview / 'preview.jpg', quality=90)
        for index, (mask, _) in enumerate(instances):
            check_active()
            Image.fromarray(mask.astype(np.uint8) * 255).save(preview / f'{index}.png')
        with subprocess.Popen([str(helper), folder], stdout=subprocess.PIPE, text=True) as picker:
            try:
                while True:
                    check_active()
                    try:
                        output, _ = picker.communicate(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if picker.poll() is None:
                    picker.kill()
            if picker.returncode == 2:
                raise SelectionCancelled('Match selection cancelled')
            if picker.returncode != 0:
                raise RuntimeError('The match picker could not display the preview')
    answer = output.strip()
    if answer == 'all':
        return None
    indices = [int(value) for value in answer.split(',')]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(instances) for i in indices):
        raise ValueError('Invalid match selection')
    return indices


def restrict_to_picks(instances, indices, combined, probability, inverted):
    mask = np.zeros_like(combined)
    membership = np.zeros_like(probability) if probability is not None else None
    for i in indices:
        binary, confidence = instances[i]
        mask |= binary
        if membership is not None:
            np.maximum(membership, confidence, out=membership)
    if inverted:
        return ~mask, None if membership is None else 1.0 - membership
    # The original compound result already accounts for all exclusion terms.
    mask &= combined
    if membership is not None:
        np.minimum(membership, probability, out=membership)
    return mask, membership
