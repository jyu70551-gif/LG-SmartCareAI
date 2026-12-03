"""Stream a recording at real-time speed and display server notifications."""
import argparse
import asyncio
import json

async def main():
    import numpy as np
    import soundfile as sf
    import websockets
    from scipy.signal import resample_poly
    from math import gcd
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--url', default='ws://127.0.0.1:8000/ws/audio')
    args = parser.parse_args()
    audio, sr = sf.read(args.audio, dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000); audio = resample_poly(audio, 16000//g, sr//g)
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()
    async with websockets.connect(args.url) as ws:
        async def receive():
            async for item in ws:
                print(json.dumps(json.loads(item), ensure_ascii=False), flush=True)
        task = asyncio.create_task(receive())
        for offset in range(0, len(pcm), 32000):
            await ws.send(pcm[offset:offset+32000]); await asyncio.sleep(1)
        await asyncio.sleep(20)
        task.cancel()

if __name__ == '__main__': asyncio.run(main())
