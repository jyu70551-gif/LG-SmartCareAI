# Demo audio files

The included WAV files are used for the demonstration:

- `normal.wav`: synthetic wash loop with a low motor hum.
- `rinse.wav`: rinse loop from [washing machine rinse](https://freesound.org/people/afnan808/sounds/384121/).
- `spin.wav`: spin loop from [washing machine Fast Spin](https://freesound.org/people/afnan808/sounds/384118/).
- `coin.wav`: demo clip converted from `04_고장_coin_rattle_+0dB.mp3`, with its peak matched to the previous synthetic clip.
- `bearing.wav`: synthetic rough, pulsing mechanical noise representing a bearing issue.

The rinse and spin recordings are by afnan808 on Freesound and are licensed under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Clips were trimmed from the public previews, filtered, level-adjusted, and crossfaded for looping.

Replace them with appropriately licensed real audio when available. Use browser-compatible PCM WAV (mono/stereo, 44.1 or 48 kHz recommended); ensure the normal recording loops smoothly and the mix is not too loud. Missing or invalid files produce a console warning; the scenario display still works. The app caches each file until the page is reloaded.

To reproduce the synthetic samples, run `node scripts/generate-demo-audio.mjs` from `washer-simulator`. The script skips files that already exist, so it will not overwrite real recordings.
