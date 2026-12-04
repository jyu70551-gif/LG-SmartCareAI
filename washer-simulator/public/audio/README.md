# Demo audio files

The included WAV files are synthetic placeholders for a mock demonstration, not recordings, training data, or AI predictions:

- `normal.wav`: looping motor and washing-like sound.
- `coin.wav`: short metallic impacts representing a foreign object.
- `bearing.wav`: rough, pulsing mechanical noise representing a bearing issue.

Replace them with appropriately licensed real audio when available. Use browser-compatible PCM WAV (mono/stereo, 44.1 or 48 kHz recommended); ensure the normal recording loops smoothly and the mix is not too loud. Missing or invalid files produce a console warning; the scenario display still works. The app caches each file until the page is reloaded.

To reproduce the synthetic samples, run `node scripts/generate-demo-audio.mjs` from `washer-simulator`. The script skips files that already exist, so it will not overwrite real recordings.
