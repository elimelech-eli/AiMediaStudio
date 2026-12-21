"""Face-embedding identity scoring for the Studio audit gate.

The anatomy gate (studio_audit) counts heads and hands; this module
answers the other recurring triage question -- "is that face actually
HER?" -- with a local ArcFace-class embedding model, CPU only.

Character PROFILES, never hard-coded people. A JSON config lists any
number of profiles:

    {"profiles": [
      {"name": "Nyxie", "references": "D:/.../nyxie-dataset",
       "threshold": 0.40, "enabled": true}, ...]}

``references`` is a folder of enrolled reference images. Adding a
character is a config entry + a folder + an enroll run -- no code
change (see STUDIO_AUDIT_GATE_SPEC.md, "Adding a character").

Config discovery: $STUDIO_AUDIT_PROFILES, else audit-profiles.json
beside this file, else none (identity reports identity_unavailable).
Enrollment embeds every reference image once and caches the vectors in
audit-embedding-cache.json beside the config, keyed by file path +
size + mtime, so re-enrollment after adding references is cheap.

Per image: detect the largest face, embed it, cosine-score against
EVERY enabled profile (best + mean vs its reference set). The report
lands in media['audit']['identity']:

    status        "ok" | "identity_unavailable" | "no_face" |
                  "unverified"
    intended      profile the job specified, or None
    best_match    profile with the highest best-score, or None
    scores        {profile: {"best": float, "mean": float,
                             "references": int}}
    flags         IDENTITY_SUSPECT | IDENTITY_UNVERIFIED | NO_FACE

Semantics (flags only, same contract as the anatomy gate):
- NO_FACE is NOT a failure: back/profile shots legitimately hide the
  face. It is reported so a human knows identity went unchecked.
- IDENTITY_SUSPECT when an intended profile is known and the face
  scores below that profile's threshold OR best-matches a DIFFERENT
  profile (the cross-girl swap case: a Vixen face in a Nyxie job).
  With no intended profile, only per-profile scores + best_match are
  reported -- no suspect flag, there is nothing to be suspect against.
- IDENTITY_UNVERIFIED when a face is present but unusable (extreme
  angle / low detector confidence), or the embedder is unavailable
  (then status is identity_unavailable). A score flags for Nyxie's /
  Eli's review; it never acquits and never deletes.

Embedder: InsightFace (buffalo_l, ArcFace) via onnxruntime when
importable -- an OPTIONAL dependency behind a guard, because its
install can fight the engine env. The model pack downloads once, at
first enrollment, into the InsightFace cache; the gate itself never
downloads at audit time (an un-enrolled / un-downloaded model reports
identity_unavailable). Without it, everything else in the gate works
exactly as before.

Thresholds: default 0.40 cosine. Embeddings drift with extreme angle
and expression, and generated faces vary more than photos -- calibrate
per profile against its keeper set before trusting the number (spec
has the procedure). The default is a flag-raiser, not a verdict.

CLI (enrollment + smoke):
    python studio_identity.py enroll [--config PATH]
    python studio_identity.py audit IMAGE [--profile NAME]
"""
import json, math, os, sys
from pathlib import Path

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
DEFAULT_THRESHOLD = 0.40
# A face turned further than this (degrees yaw) or detected weaker
# than this is present-but-unusable for identity.
MAX_YAW_DEGREES = 45.0
MIN_FACE_CONFIDENCE = 0.6


# ------------------------------------------------------------------ config

def find_config():
    override = os.environ.get('STUDIO_AUDIT_PROFILES')
    if override:
        return Path(override)
    candidate = Path(__file__).with_name('audit-profiles.json')
    return candidate if candidate.is_file() else None


def load_profiles(config_path=None):
    """Enabled profiles from config; [] when no config / unreadable."""
    path = Path(config_path) if config_path else find_config()
    if path is None or not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return []
    profiles = []
    for entry in data.get('profiles', []):
        if not entry.get('enabled', True) or not entry.get('name'):
            continue
        profiles.append({
            'name': str(entry['name']),
            'references': str(entry.get('references', '')),
            'threshold': float(entry.get('threshold', DEFAULT_THRESHOLD)),
        })
    return profiles


# ------------------------------------------------------------------ embedder

class InsightFaceEmbedder:
    """ArcFace via InsightFace; raises ImportError when unavailable."""

    def __init__(self, model='buffalo_l'):
        import insightface  # optional dependency, guarded by caller
        self.app = insightface.app.FaceAnalysis(
            name=model, providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def embed(self, image_path):
        """(vector, {'confidence': float, 'yaw': float}) or None."""
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        faces = self.app.get(image)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                   * (f.bbox[3] - f.bbox[1]))
        yaw = None
        if getattr(face, 'pose', None) is not None:
            yaw = abs(float(face.pose[1]))
        return ([float(v) for v in face.normed_embedding],
                {'confidence': float(face.det_score), 'yaw': yaw})


_EMBEDDER = 'unset'


def get_embedder(factory=None):
    """Process-wide embedder singleton; None when unavailable."""
    global _EMBEDDER
    if factory is not None:
        return factory()
    if _EMBEDDER == 'unset':
        try:
            _EMBEDDER = InsightFaceEmbedder()
        except Exception:
            _EMBEDDER = None
    return _EMBEDDER


# ------------------------------------------------------------------ math

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ------------------------------------------------------------------ enrollment

def _cache_path(config_path):
    return Path(config_path).with_name('audit-embedding-cache.json')


def _load_cache(config_path):
    try:
        return json.loads(_cache_path(config_path).read_text(encoding='utf-8'))
    except Exception:
        return {}


def enroll(profiles, config_path, embedder):
    """Embed every profile's reference folder. Returns {name: [vectors]}.

    Results are cached beside the config, keyed by absolute path +
    size + mtime; unchanged references are not re-embedded. Reference
    images with no detectable face are skipped (counted in the cache
    entry as faceless so they are not retried every run).
    """
    cache = _load_cache(config_path)
    enrolled = {}
    dirty = False
    for profile in profiles:
        folder = Path(profile['references'])
        vectors = []
        if folder.is_dir():
            for image in sorted(folder.iterdir()):
                if image.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                key = str(image.resolve())
                stat = image.stat()
                entry = cache.get(key)
                if (entry and entry.get('size') == stat.st_size
                        and entry.get('mtime') == int(stat.st_mtime)):
                    if entry.get('vector'):
                        vectors.append(entry['vector'])
                    continue
                result = embedder.embed(image) if embedder else None
                cache[key] = {'size': stat.st_size,
                              'mtime': int(stat.st_mtime),
                              'vector': result[0] if result else None}
                dirty = True
                if result:
                    vectors.append(result[0])
        enrolled[profile['name']] = vectors
    if dirty and config_path:
        try:
            _cache_path(config_path).write_text(
                json.dumps(cache), encoding='utf-8')
        except Exception:
            pass
    return enrolled


# ------------------------------------------------------------------ scoring

def score_faces(embedding, enrolled):
    """{profile: {best, mean, references}} for one face embedding."""
    scores = {}
    for name, vectors in enrolled.items():
        if not vectors:
            scores[name] = {'best': None, 'mean': None, 'references': 0}
            continue
        sims = [cosine(embedding, v) for v in vectors]
        scores[name] = {'best': round(max(sims), 4),
                        'mean': round(sum(sims) / len(sims), 4),
                        'references': len(vectors)}
    return scores


def identity_report(path, intended=None, config_path=None, embedder='auto',
                    profiles=None, enrolled=None):
    """Identity section of the audit report. Never raises."""
    report = {'status': 'identity_unavailable', 'intended': intended,
              'best_match': None, 'scores': {}, 'flags': []}
    try:
        if embedder == 'auto':
            embedder = get_embedder()
        if embedder is None:
            return report
        if profiles is None:
            profiles = load_profiles(config_path)
        if not profiles:
            return report
        if enrolled is None:
            enrolled = enroll(profiles, config_path or find_config(),
                              embedder)
        if not any(enrolled.get(p['name']) for p in profiles):
            return report
        result = embedder.embed(Path(path))
        if result is None:
            # No detectable face: legitimate for back/profile shots,
            # explicitly NOT a failure and NOT a suspect flag.
            report['status'] = 'no_face'
            report['flags'] = ['NO_FACE']
            return report
        vector, quality = result
        if (quality.get('confidence') is not None
                and quality['confidence'] < MIN_FACE_CONFIDENCE) or (
                quality.get('yaw') is not None
                and quality['yaw'] > MAX_YAW_DEGREES):
            report['status'] = 'unverified'
            report['flags'] = ['IDENTITY_UNVERIFIED']
            return report
        scores = score_faces(vector, enrolled)
        report['scores'] = scores
        scored = {p['name']: scores[p['name']]['best'] for p in profiles
                  if scores[p['name']]['best'] is not None}
        if scored:
            report['best_match'] = max(scored, key=scored.get)
        report['status'] = 'ok'
        if intended:
            match = next((p for p in profiles if p['name'] == intended),
                         None)
            if match is not None:
                own = scores[intended]['best']
                if (own is None or own < match['threshold']
                        or report['best_match'] != intended):
                    report['flags'] = ['IDENTITY_SUSPECT']
        return report
    except Exception:
        report = {'status': 'identity_unavailable', 'intended': intended,
                  'best_match': None, 'scores': {}, 'flags': []}
        return report


# ------------------------------------------------------------------ CLI

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ('enroll', 'audit'):
        print(__doc__.split('CLI (enrollment + smoke):')[1].strip())
        return 2
    config = None
    if '--config' in argv:
        config = argv[argv.index('--config') + 1]
    profiles = load_profiles(config)
    embedder = get_embedder()
    if embedder is None:
        print('identity_unavailable: insightface/onnxruntime not importable')
        return 1
    if not profiles:
        print('no enabled profiles (config: %s)' % (config or find_config()))
        return 1
    config_path = Path(config) if config else find_config()
    if argv[0] == 'enroll':
        enrolled = enroll(profiles, config_path, embedder)
        for name, vectors in enrolled.items():
            print('%s: %d reference embeddings' % (name, len(vectors)))
        return 0
    intended = None
    if '--profile' in argv:
        intended = argv[argv.index('--profile') + 1]
    print(json.dumps(identity_report(argv[1], intended=intended,
                                     config_path=config_path,
                                     embedder=embedder, profiles=profiles),
                     indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
