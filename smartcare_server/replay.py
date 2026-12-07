"""Stream a recording at real-time speed and display server notifications."""
import argparse
import asyncio
import json
from uuid import UUID
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

async def main():
    import numpy as np
    import soundfile as sf
    import websockets
    from scipy.signal import resample_poly
    from math import gcd
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--url', default='ws://127.0.0.1:8000/ws/audio')
    parser.add_argument('--user-id', type=UUID)
    parser.add_argument('--device-id', type=UUID)
    args = parser.parse_args()
    audio, sr = sf.read(args.audio, dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000); audio = resample_poly(audio, 16000//g, sr//g)
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()
    parts = urlsplit(args.url)
    query = dict(parse_qsl(parts.query))
    if args.user_id: query['user_id'] = str(args.user_id)
    if args.device_id: query['device_id'] = str(args.device_id)
    url = urlunsplit(parts._replace(query=urlencode(query)))
    async with websockets.connect(url) as ws:
        async def receive():
            async for item in ws:
                print(json.dumps(json.loads(item), ensure_ascii=False), flush=True)
        task = asyncio.create_task(receive())
        for offset in range(0, len(pcm), 32000):
            await ws.send(pcm[offset:offset+32000]); await asyncio.sleep(1)
        await ws.send(json.dumps({'type': 'end'}))
        await asyncio.wait_for(task, timeout=90)

if __name__ == '__main__': asyncio.run(main())
