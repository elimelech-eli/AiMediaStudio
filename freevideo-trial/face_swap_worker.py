"""Face-swap worker (PR #120): one video's frames, swapped
toward one character's averaged ref identity.

Run by studio_face_swap with the AUDITOR's venv python --
this script's imports (insightface, onnxruntime, opencv,
numpy) are that venv's stack, NOT the Studio backend's, and
it must never be imported by the backend. The recipe is the
house-proven one: source identity = the averaged,
renormalized embeddings of the character's enrolled auditor
refs (computed by the caller, handed in as JSON); per frame,
the LARGEST detected face is swapped via inswapper_128 with
paste_back; a frame with no detected face is copied through
unchanged, so the output frame count always equals the
input's. A JSON report (frames, swapped, provider) lands at
--report; any failure exits nonzero with the reason on
stderr, and the caller keeps the pre-swap file.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace


def _providers(ort):
    available = ort.get_available_providers()
    providers = [name for name in
                 ('CUDAExecutionProvider', 'CPUExecutionProvider')
                 if name in available]
    return providers or ['CPUExecutionProvider']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--auditor-root', required=True)
    parser.add_argument('--source', required=True,
                        help='JSON: {character, sources, embedding}')
    parser.add_argument('--frames', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args(argv)
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        from insightface.model_zoo import get_model
    except Exception as exc:
        print('face-swap worker: missing dependency: %s' % exc,
              file=sys.stderr)
        return 2
    source = json.loads(Path(args.source).read_text(encoding='utf-8'))
    embedding = np.array(source['embedding'], dtype=np.float32)
    # inswapper reads the source face's embedding; hand it the
    # averaged identity under both attribute names insightface
    # versions have used.
    source_face = SimpleNamespace(embedding=embedding,
                                  normed_embedding=embedding)
    providers = _providers(ort)
    # onnxruntime-gpu's pip CUDA/cuDNN runtimes reach the
    # DLL search path only once preloaded; a session created
    # without the preload can demote silently to CPU even
    # while CUDA lists as available (the #129/#131 deploy
    # proof: a 510s CPU swap, GPU flat, on a venv whose
    # provider list read [Tensorrt, CUDA, CPU]). preload_dlls
    # is ORT's own documented mechanism for exactly this;
    # its outcome rides the report either way, and the
    # fallback check below names any demotion that still
    # happens -- a silent CPU swap never ships again.
    preload_state = 'unavailable'
    preload_dlls = getattr(ort, 'preload_dlls', None)
    if preload_dlls is not None:
        try:
            preload_dlls()
            preload_state = 'ok'
        except Exception as exc:
            preload_state = 'failed: %s' % exc
    app = FaceAnalysis(name='buffalo_l', root=args.auditor_root,
                       providers=providers)
    app.prepare(ctx_id=0 if providers[0] == 'CUDAExecutionProvider'
                else -1, det_size=(640, 640))
    swapper = get_model(args.model, providers=providers)
    provider = providers[0]
    session = getattr(swapper, 'session', None)
    if session is not None and session.get_providers():
        provider = session.get_providers()[0]
    fallback = None
    if (providers[0] == 'CUDAExecutionProvider'
            and provider != 'CUDAExecutionProvider'):
        fallback = ('CUDA was requested first and listed as '
                    'available, but the swapper session was '
                    'created on %s' % provider)
    # Stage timings (PR #133): the #132 proof put the
    # swapper session on the card and the wall clock did
    # not move -- 531s for 248 frames with the session
    # resident. The session was never the whole cost; the
    # split below is how the next fix is chosen by
    # measurement instead of by the next assumption:
    # read (PNG decode), face_analysis (detect + align +
    # recognize, the app.get call), swap (inswapper +
    # paste-back), write (PNG encode). The detector's own
    # session provider is reported beside the swapper's --
    # until now only the swapper's was ever read, so a
    # detector demotion was inexpressible.
    detector_provider = None
    detection = app.models.get('detection') \
        if hasattr(app, 'models') else None
    det_session = getattr(detection, 'session', None)
    if det_session is not None and det_session.get_providers():
        detector_provider = det_session.get_providers()[0]
    import time as _time
    totals = dict(read=0.0, face_analysis=0.0, swap=0.0,
                  write=0.0)
    run_started = _time.monotonic()
    frames = sorted(Path(args.frames).glob('*.png'))
    out_dir = Path(args.out)
    swapped = 0
    for frame_path in frames:
        target_path = out_dir / frame_path.name
        tick = _time.monotonic()
        image = cv2.imread(str(frame_path))
        totals['read'] += _time.monotonic() - tick
        tick = _time.monotonic()
        faces = app.get(image) if image is not None else []
        totals['face_analysis'] += _time.monotonic() - tick
        if not faces:
            # No face to rescue in this frame: pass it through
            # untouched (the caller's frame count proves the
            # pass-through happened).
            shutil.copyfile(frame_path, target_path)
            continue
        target = max(
            faces,
            key=lambda face: (face.bbox[2] - face.bbox[0])
            * (face.bbox[3] - face.bbox[1]))
        tick = _time.monotonic()
        image = swapper.get(image, target, source_face,
                            paste_back=True)
        totals['swap'] += _time.monotonic() - tick
        tick = _time.monotonic()
        written = cv2.imwrite(str(target_path), image)
        totals['write'] += _time.monotonic() - tick
        if not written:
            print('face-swap worker: could not write %s'
                  % target_path, file=sys.stderr)
            return 3
        swapped += 1
    total_s = _time.monotonic() - run_started
    timings = {name: round(seconds, 2)
               for name, seconds in totals.items()}
    timings['total'] = round(total_s, 2)
    timings['other'] = round(max(
        0.0, total_s - sum(totals.values())), 2)
    Path(args.report).write_text(json.dumps(dict(
        frames=len(frames), swapped=swapped, provider=provider,
        providers_requested=providers, preload=preload_state,
        fallback=fallback, detector_provider=detector_provider,
        timings=timings)), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
