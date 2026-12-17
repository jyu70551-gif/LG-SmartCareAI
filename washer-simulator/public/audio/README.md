# Demo audio files

`*_plus24_50s.wav` 파일 5개는 사용자가 제공한 `demo_five_kinds_plus24.zip`의 mixtures 폴더에서 가져온 50초 시연 합성음입니다. 금속 충돌, 탈수 치우침, 덜덜 진동, 끽끽 마찰, 급수 쉬익 버튼에 각각 연결합니다. 배경이 이미 포함되어 있어 재생 중에는 일반 코스 소리를 중지합니다. 원본 참고음을 재사용한 시연이며 독립 평가가 아닙니다. 베어링은 이번 버튼 구성에서 제외했습니다.

Mega 배선: D2 금속 충돌, D4 리셋, D5 탈수 치우침, D6 덜덜 진동, D7 끽끽 마찰, D9 급수 쉬익. 버튼 반대쪽은 GND, 경고 LED는 D13입니다. D8은 제공된 배선 확인용 LOW 출력이며 전용 GND 핀 사용을 권장합니다. 시뮬레이터에서 Chrome 또는 Edge로 보드를 연결하고 키 1~5와 0으로도 시험할 수 있습니다. 리셋은 이상 상태를 해제하며 누를 때마다 선택된 코스를 시작·재개하거나 일시정지합니다. 8770 소리 상담 서버와 8034 선택 모델 서버가 실행 중이면 버튼별 50초 합성 음원을 모델로 분석해 휴대폰 알림에 표시합니다. 녹음 파일 전체를 미리 분석하는 시연이며 실시간 마이크 분석이 아닙니다.

The included WAV files are used for the demonstration:

- `normal.wav`: synthetic wash loop with a low motor hum.
- `rinse.wav`: rinse loop from [washing machine rinse](https://freesound.org/people/afnan808/sounds/384121/).
- `spin.wav`: spin loop from [washing machine Fast Spin](https://freesound.org/people/afnan808/sounds/384118/).
- `coin.wav`: demo clip converted from `04_고장_coin_rattle_+0dB.mp3`, with its peak matched to the previous synthetic clip.
- `bearing.wav`: synthetic rough, pulsing mechanical noise representing a bearing issue.

The rinse and spin recordings are by afnan808 on Freesound and are licensed under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Clips were trimmed from the public previews, filtered, level-adjusted, and crossfaded for looping.

Replace them with appropriately licensed real audio when available. Use browser-compatible PCM WAV (mono/stereo, 44.1 or 48 kHz recommended); ensure the normal recording loops smoothly and the mix is not too loud. Missing or invalid files produce a console warning; the scenario display still works. The app caches each file until the page is reloaded.

To reproduce the synthetic samples, run `node scripts/generate-demo-audio.mjs` from `washer-simulator`. The script skips files that already exist, so it will not overwrite real recordings.
