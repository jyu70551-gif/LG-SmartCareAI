"""User-selected exclusions from reference adaptation (not event classes)."""
from pathlib import Path
import hashlib

EXCLUDED_REFERENCES={
    'lg_squeak_model_segment_04-08s.wav':'a9eb27ad2891d7eec418f2119a3f50d14909c6650e9614683487fba1d04f4898'
}


def is_excluded_reference(path,sha256=None):
    return Path(path).name.lower() in EXCLUDED_REFERENCES or (sha256 is not None and sha256.lower() in EXCLUDED_REFERENCES.values())


def allowed_reference(path):
    if is_excluded_reference(path):return False
    with Path(path).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return not is_excluded_reference(path,digest)
