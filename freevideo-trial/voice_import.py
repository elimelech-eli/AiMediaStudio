"""Voice-profile import converter (PR #121).

Run by voice_studio with the VOICE venv python (the same
interpreter voice_job.py runs under): this script's imports
(soundfile, torchaudio) are that venv's stack, and it must
never be imported by the backend. It converts one supplied
recording into the exact reference format a design-born
profile carries -- 24 kHz, mono, PCM_16 WAV, the format
voice_job.py writes and the clone route reads -- so an
imported profile is indistinguishable from a designed one:

    voice_import.py <source> <dest.wav>

Any container libsndfile decodes (wav/mp3/flac/ogg/m4a) is
accepted. The conversion is format-only: channels are mixed
to mono and the audio is resampled; nothing is trimmed,
normalized, or otherwise editorialized -- the transcript
must match the supplied recording as it stands. A JSON
report ({source_seconds, seconds, sample_rate, frames})
lands on stdout; a failure exits nonzero with the reason on
stderr, and the caller refuses the import by that name.
"""
import json
import sys
from pathlib import Path

TARGET_RATE = 24000


def main(argv):
    if len(argv) != 3:
        print('usage: voice_import.py <source> <dest.wav>',
              file=sys.stderr)
        return 2
    source, dest = Path(argv[1]), Path(argv[2])
    try:
        import soundfile as sf
        import torch
        import torchaudio
    except Exception as exc:
        print('voice import: missing dependency: %s' % exc,
              file=sys.stderr)
        return 2
    try:
        data, rate = sf.read(str(source), dtype='float32',
                             always_2d=True)
    except Exception as exc:
        print('voice import: could not decode %s: %s'
              % (source.name, exc), file=sys.stderr)
        return 3
    if data.shape[0] < 1:
        print('voice import: %s holds no audio' % source.name,
              file=sys.stderr)
        return 3
    source_seconds = data.shape[0] / float(rate)
    mono = data.mean(axis=1)
    if rate != TARGET_RATE:
        waveform = torch.from_numpy(mono).unsqueeze(0)
        waveform = torchaudio.transforms.Resample(
            int(rate), TARGET_RATE)(waveform)
        mono = waveform.squeeze(0).numpy()
    import soundfile as sf
    sf.write(str(dest), mono, TARGET_RATE, subtype='PCM_16')
    print(json.dumps(dict(source_seconds=round(source_seconds, 3),
                          seconds=round(len(mono) / TARGET_RATE, 3),
                          sample_rate=TARGET_RATE,
                          frames=int(len(mono)))))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
