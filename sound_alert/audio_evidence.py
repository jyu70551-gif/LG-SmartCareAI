"""Retain merged abnormal intervals with one second of context; never retain normal-only windows."""
import hashlib
import io
from pathlib import Path
import wave
from uuid import uuid4

ROOT = Path(__file__).parent / 'data' / 'event_audio'

def clip_path(key):
    root = ROOT.resolve()
    path = (root / key).resolve()
    if path.parent != root or path.suffix != '.wav':
        raise ValueError('Invalid audio storage key')
    return path

def save_clips(pcm, events):
    if len(pcm) != 320000: raise ValueError('Expected a 10-second PCM16 window')
    intervals = sorted((max(0., float(e['onset'])-1), min(10., float(e['offset'])+1))
                       for e in events if not e['normal'])
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]: merged[-1][1] = max(end, merged[-1][1])
        else: merged.append([start, end])
    if not merged: return []
    ROOT.mkdir(parents=True, exist_ok=True)
    clips = []
    try:
        for start, end in merged:
            clip_id = str(uuid4())
            key = clip_id + '.wav'
            path = clip_path(key)
            buffer = io.BytesIO()
            with wave.open(buffer, 'wb') as out:
                out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000)
                out.writeframes(pcm[round(start*16000)*2:round(end*16000)*2])
            data = buffer.getvalue()
            path.write_bytes(data)
            clips.append(dict(id=clip_id, start_s=start, end_s=end, storage_key=key,
                              sha256=hashlib.sha256(data).hexdigest(), byte_size=len(data), sample_rate=16000))
        return clips
    except Exception:
        remove_clips(clips)
        raise

def remove_clips(clips):
    for clip in clips:
        clip_path(clip['storage_key']).unlink(missing_ok=True)
