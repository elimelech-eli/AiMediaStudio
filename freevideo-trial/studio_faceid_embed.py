"""One-shot buffalo_l face embedding for the SDXL FaceID adapter.

This helper is NOT run by the Studio backend directly. It is run as
a subprocess with the AUDITOR's own provisioned interpreter
(studio_auditor.venv_python(auditor_root)) by
studio_model_swap.SdxlAdapter when the unified engine env cannot
import insightface in-process: the auditor venv is the environment
that is guaranteed to carry the pinned identity stack
(requirements-auditor.txt) and the buffalo_l pack under the auditor
root's models/ folder.

Contract: exactly one JSON object on stdout --
    {"embedding": [512 floats]}   largest face's normed_embedding
    {"embedding": null}           no face detected in the image
    {"error": "..."}              anything else that went wrong
Exit code 0 for the first two, 1 for an error object. The vector is
the InsightFace buffalo_l (w600k_r50) normed_embedding -- the exact
embedding space IP-Adapter FaceID was trained on.
"""
import argparse, json, sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--root', required=True,
                        help='auditor root (models/buffalo_l lives '
                             'under it, InsightFace root convention)')
    args = parser.parse_args()
    try:
        import cv2
        import insightface
        app = insightface.app.FaceAnalysis(
            name='buffalo_l', root=args.root,
            providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        image = cv2.imread(args.image)
        if image is None:
            print(json.dumps(
                {'error': 'unreadable image: %s' % args.image}))
            return 1
        faces = app.get(image)
        if not faces:
            print(json.dumps({'embedding': None}))
            return 0
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                   * (f.bbox[3] - f.bbox[1]))
        print(json.dumps(
            {'embedding': [float(v) for v in face.normed_embedding]}))
        return 0
    except Exception as exc:
        print(json.dumps(
            {'error': '%s: %s' % (type(exc).__name__, exc)}))
        return 1


if __name__ == '__main__':
    sys.exit(main())
