"""log-mel features + frame targets for the SED dataset (v2).
mel: 64 bins, 16 kHz, n_fft 1024, hop 320 (20 ms) -> 500 frames per 10 s clip.
targets: (500, 9) for the 9 trainable classes; unknown_grind kept separately (test only)."""
import json, glob, numpy as np, soundfile as sf, torch, torchaudio
D = '/home/claude/sed_ds4'
CLASSES = ['inlet_hiss', 'unbalance_knock', 'rattle_buzz', 'coin_hits', 'snag_squeal', 'bearing_wear', 'door_lock', 'door_unlock', 'gear_click']
HOP = 0.02; T = 500
mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=320, n_mels=64, f_min=20, f_max=8000)
for split in ['train', 'val', 'test']:
    labs = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/lab/{split}/*.json'))]
    X = np.zeros((len(labs), 64, T), np.float16); Y = np.zeros((len(labs), T, len(CLASSES)), np.uint8); U = np.zeros((len(labs), T), np.uint8)
    for i, d in enumerate(labs):
        y, _ = sf.read(f"{D}/audio/{split}/{d['clip']}.flac", dtype='float32')
        with torch.no_grad(): M = torch.log(mel(torch.from_numpy(y)) + 1e-8)[:, :T]
        X[i] = M.numpy()
        for e in d['events']:
            a, b = int(round(e['onset'] / HOP)), int(round(e['offset'] / HOP)) + 1
            if e['type'] == 'unknown_grind': U[i, a:b] = 1
            else: Y[i, a:b, CLASSES.index(e['type'])] = 1
    np.savez(f'/home/claude/sedm3/{split}.npz', X=X, Y=Y, U=U, clips=np.array([d['clip'] for d in labs]))
    print(split, X.shape, 'positive frame rate per class', np.round(Y.mean((0, 1)), 4))
