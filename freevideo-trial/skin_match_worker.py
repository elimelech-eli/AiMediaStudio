"""Skin color-match worker (PR #123): nudge each frame's
skin palette statistics toward the character's anchor
baseline.

Run by studio_skin_match with the AUDITOR's venv python --
this script's imports (opencv, numpy) and its skin
measurement (studio_auditor.skin_mask / skin_stats) are
that venv's stack, and it must never be imported by the
Studio backend. Per frame: measure the skin pixels'
CIELAB statistics; where skin is measurable, apply a
Reinhard-style mean/std transfer toward the baseline,
RESTRICTED to the skin mask (feathered at its edge). The
transfer is clamped -- per-channel gain within [0.5, 2],
mean shift within +/-15 Lab units -- because the stage is
a nudge, not a rescue: a frame too far gone for a nudge is
the drift gate's re-roll, not this stage's repaint. It
corrects palette (means) and contrast spread (stds);
texture energy itself is not editable by a color
transfer, and the worker does not pretend otherwise. A
frame with no measurable skin is copied through
unchanged, so the output frame count always equals the
input's. A JSON report (frames, matched) lands at
--report; any failure exits nonzero with the reason on
stderr, and the caller keeps the pre-match file.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GAIN_MIN, GAIN_MAX = 0.5, 2.0
SHIFT_MAX = 15.0
STD_FLOOR = 1.0


def match_frame(frame, baseline, auditor):
    """The matched frame, or None when the frame holds no
    measurable skin (the caller copies it through)."""
    import cv2
    import numpy as np
    stats = auditor.skin_stats(frame)
    if stats is None:
        return None
    mean, std, _count = baseline
    mask = auditor.skin_mask(frame)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    adjusted = lab.copy()
    for channel in range(3):
        gain = (max(std[channel], STD_FLOOR)
                / max(stats[3 + channel], STD_FLOOR))
        gain = min(GAIN_MAX, max(GAIN_MIN, gain))
        shift = (mean[channel] - stats[channel])
        shift = min(SHIFT_MAX, max(-SHIFT_MAX, shift))
        target_mean = stats[channel] + shift
        adjusted[:, :, channel] = (
            (lab[:, :, channel] - stats[channel]) * gain
            + target_mean)
    alpha = cv2.GaussianBlur(mask.astype(np.float32),
                             (0, 0), 2.0)[:, :, None]
    blended = lab * (1.0 - alpha) + adjusted * alpha
    blended[:, :, 0] = np.clip(blended[:, :, 0] * 255.0 / 100.0,
                               0, 255)
    blended[:, :, 1] = np.clip(blended[:, :, 1] + 128.0, 0, 255)
    blended[:, :, 2] = np.clip(blended[:, :, 2] + 128.0, 0, 255)
    return cv2.cvtColor(blended.astype(np.uint8),
                        cv2.COLOR_Lab2BGR)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True,
                        help='JSON: {mean: [7], std: [7]}')
    parser.add_argument('--frames', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args(argv)
    try:
        import cv2  # noqa: F401
        import studio_auditor as auditor
    except Exception as exc:
        print('skin match: missing dependency: %s' % exc,
              file=sys.stderr)
        return 2
    try:
        spec = json.loads(Path(args.baseline).read_text(
            encoding='utf-8'))
        baseline = ([float(v) for v in spec['mean']],
                    [float(v) for v in spec['std']], 0)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('skin match: unreadable baseline: %s' % exc,
              file=sys.stderr)
        return 2
    frames_dir, out_dir = Path(args.frames), Path(args.out)
    names = sorted(p.name for p in frames_dir.glob('*.png'))
    if not names:
        print('skin match: no frames to match', file=sys.stderr)
        return 3
    matched = 0
    for name in names:
        frame = cv2.imread(str(frames_dir / name))
        if frame is None:
            print('skin match: unreadable frame %s' % name,
                  file=sys.stderr)
            return 3
        result = match_frame(frame, baseline, auditor)
        if result is None:
            shutil.copyfile(frames_dir / name, out_dir / name)
        else:
            matched += 1
            if not cv2.imwrite(str(out_dir / name), result):
                print('skin match: could not write %s' % name,
                      file=sys.stderr)
                return 3
    Path(args.report).write_text(json.dumps(
        dict(frames=len(names), matched=matched)),
        encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
