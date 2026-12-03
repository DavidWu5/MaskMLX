"""Wait for Lightroom's saved Subject mask to be readable before submitting a job."""
import struct
import subprocess
import sys
import time
from pathlib import Path

from lxml import etree as ET

from encoder import CRS, RDF, parse_acr, read_metadata


def check_template(photo, count, name):
    acr, xmp = read_metadata(photo)
    root = ET.fromstring(xmp)
    groups = root.find(f'.//{CRS}MaskGroupBasedCorrections/{RDF}Seq')
    if groups is None or len(groups) != count:
        raise ValueError('Waiting for the saved mask count')
    matches = [desc for desc in groups.findall(f'{RDF}li/{RDF}Description')
               if desc.get(CRS + 'CorrectionName') == name]
    if len(matches) != 1:
        raise ValueError('Waiting for the new Subject mask')
    masks = matches[0].findall(f'{CRS}CorrectionMasks/{RDF}Seq/{RDF}li')
    if len(masks) != 1 or masks[0].get(CRS + 'What') != 'Mask/Image':
        raise ValueError('Waiting for the Subject mask component')
    if masks[0].get(CRS + 'MaskSubType') != '1':
        raise ValueError('Waiting for the native Subject raster')
    digest = bytes.fromhex(masks[0].get(CRS + 'MaskDigest', ''))
    if digest not in parse_acr(acr):
        raise ValueError('Waiting for the saved mask raster')


def wait_for_template(photo, count, name, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            check_template(photo, count, name)
            return
        except (OSError, ValueError, ET.XMLSyntaxError, AssertionError, KeyError,
                struct.error, subprocess.CalledProcessError):
            # XMP and its associated raster can become visible on different polls.
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.15)


if __name__ == '__main__':
    try:
        wait_for_template(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
    except Exception as error:
        sys.exit(f'Lightroom template unavailable: {error}')
