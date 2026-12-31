"""Local media auditor: identity + anatomy accounting for dataset shots.

Phase 1 of moving dataset-candidate triage onto Eli's machine. The
Studio's built-in audit gate (studio_audit) already flags crude counts
inside the job pipeline, and studio_identity scores a job's face
against enrolled profiles -- but dataset candidates arrive as FOLDERS
of stills, judged against the strict keeper bar (limb accounting,
finger counts, proportions, face identity first). This tool audits a
whole folder offline, on CPU, and writes a JSON ledger an agent can
read for the price of a text file instead of opening every image:

    file            image file name
    face_count      faces detected (InsightFace buffalo_l)
    identity_score  best cosine of any face vs the character's
                    reference embeddings (leave-one-out: a reference
                    image is never scored against itself), or None
    person_count    persons detected (YOLO11n ONNX, COCO class 0)
    limbs           {"arms": n, "legs": n} pose-accounted limbs
                    (MediaPipe Pose; a limb counts when shoulder/hip,
                    elbow/knee and wrist/ankle are all visibility
                    > 0.5 -- the studio_audit convention)
    leg_torso_ratio mean hip->ankle distance / shoulder-midpoint to
                    hip-midpoint distance (2D image coordinates), or
                    None when the legs/torso are not both in frame
    hands           [{"finger_count_extended": n}] per detected hand
                    (MediaPipe Hands landmarks; a finger counts as
                    extended when its tip is clearly farther from the
                    wrist than its PIP/IP joint)
    flags           machine-readable reasons (vocabulary shared with
                    studio_audit / studio_identity where they overlap)
    verdict         PASS | FLAG | FAIL

Verdict rules v1 (solo-subject dataset shots):
  FAIL  identity_mismatch   a clearly visible face (detector
                            confidence >= 0.6, |yaw| <= 45 deg, not a
                            thumbnail) scores below the character
                            threshold (default 0.40, Eli-approved)
        extra_person        person_count > 1
        duplicate_face      2+ faces and the second face is a real
                            figure (>= 25% of the largest face's area,
                            confidence >= 0.6), not a poster fleck
        extra_hand          more than 2 hands detected
  FLAG  limb_unaccounted    a limb chain whose shoulder/hip is in
                            frame and visible, but whose remaining
                            joints sit in frame with visibility
                            <= 0.2. Calibration v1 (34/34 keepers,
                            2026-12-23) showed pose visibility on
                            generated images is too noisy for this to
                            carry a FAIL alone -- legitimate occlusion
                            (arm behind back, folded leg) trips it --
                            so it flags for human review instead.
        any applicable check that could not be performed (face
        hidden, hands out of frame, pose not found, proportions
        unverifiable or out of the sane band, detector disagreement
        on head orientation). Unverifiable is never a PASS on that
        axis; PASS requires every applicable check to have run and
        passed.
  The auditor FLAGS and FAILS on accounting only. Photorealism,
  trait-by-trait identity and taste stay with the human audit; Eli
  remains the final keeper judge.

Own venv, own models: the auditor does NOT live in the unified engine
env (MediaPipe's numpy pin fights it -- see requirements-audit.txt).
Install-Studio.ps1 calls the install hook below, which mirrors
studio_training.install_toolkit: pinned downloads, SHA256 verified,
an install stamp, a venv beside the models, import verification.

    python studio_auditor.py install --root DIR
    python studio_auditor.py build-refs --character nyxie \
        --from FOLDER [--root DIR]
    python studio_auditor.py FOLDER --character nyxie \
        --out ledger.json [--root DIR] [--threshold 0.40]

Audit and build-refs runs register as in-progress work with the
Studio (studio_audit_activity: a status file under <root>/activity/,
plus start/finish entries in the Studio events log) so the queue
shows the audit as WIP instead of an idle Studio. Registration is on
by default; --no-activity opts out.

Semantic stage (Pluggable Models PR 3): after the geometry verdict,
each entry also gains a ``semantic`` section when the stage is
enabled -- a local VLM's yes/no/unverifiable answers to the
character's audit checklist (studio_audit_semantic; checklist data
in audit-checklists.json). The section is data beside the verdict:
it never changes the verdict or the flags, and every failure mode
of the stage (model not installed, no checklist, runner error)
lands as a section with status unavailable/error instead of
breaking the audit. --no-semantic (or STUDIO_AUDIT_SEMANTIC=off)
skips the stage entirely and the ledger keeps its pre-PR-3 shape.

Run the audit/build-refs commands with any python: when the heavy
packages are not importable and an installed venv exists under the
auditor root, the tool re-executes itself with the venv interpreter.
"""
import hashlib, io, json, math, os, shutil, subprocess, sys, time
import urllib.request, zipfile
from pathlib import Path

# Audit visibility (PR #53): a run registers as Studio WIP through
# studio_audit_activity and brackets itself with events in the Studio
# events log, so a running audit no longer looks like an idle Studio.
# Both are best-effort -- a registration or logging failure must never
# break the audit itself.
try:
    import studio_audit_activity
except Exception:  # pragma: no cover - module ships beside this file
    studio_audit_activity = None
try:
    from studio_diagnostics import Diagnostics
except Exception:  # pragma: no cover - module ships beside this file
    Diagnostics = None

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
DEFAULT_THRESHOLD = 0.40
# A face counts as "clearly visible" for the identity FAIL at these
# bounds (mirrors studio_identity: MIN_FACE_CONFIDENCE / MAX_YAW).
MIN_FACE_CONFIDENCE = 0.6
MAX_YAW_DEGREES = 45.0
MIN_FACE_AREA_FRACTION = 0.015   # of the whole image; below = fleck
DUPLICATE_FACE_AREA_RATIO = 0.25  # 2nd face vs largest, to be a figure
PERSON_CONFIDENCE = 0.35
POSE_VIS = 0.5                    # studio_audit limb-visibility bar
MISSING_LIMB_VIS = 0.2
RATIO_BAND = (0.95, 2.1)          # sane leg/torso range; FLAG outside

MODELS = {
    'buffalo_l': {
        'url': 'https://github.com/deepinsight/insightface/releases/'
               'download/v0.7/buffalo_l.zip',
        'sha256': '80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef'
                  '46ebb28218a7b0ca2f',
        'kind': 'zip',
    },
    'yolo11n': {
        'url': 'https://github.com/ultralytics/assets/releases/'
               'download/v8.3.0/yolo11n.onnx',
        'sha256': '634279b40c07c6391472c51ad45b81ebc48706a9a1fe72'
                  'dd3396322acd0c053b',
        'kind': 'file',
        'file': 'yolo11n.onnx',
    },
}
REQUIREMENTS = Path(__file__).with_name('requirements-auditor.txt')


# ------------------------------------------------------------------ paths

def default_root():
    env = os.environ.get('STUDIO_AUDITOR_ROOT')
    if env:
        return Path(env)
    return (Path(__file__).resolve().parent.parent / 'data'
            / 'media-workspaces' / 'auditor')


def venv_python(root):
    root = Path(root)
    if os.name == 'nt':
        return root / 'venv' / 'Scripts' / 'python.exe'
    return root / 'venv' / 'bin' / 'python'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=1), encoding='utf-8')
    os.replace(tmp, path)


# ------------------------------------------------------------------ install

def _download(url, opener=None):
    opener = opener or urllib.request.urlopen
    with opener(url, timeout=300) as response:
        return response.read()


def install_auditor(root, runner=subprocess.run, opener=None):
    """Idempotent install hook (mirrors studio_training.install_toolkit).

    Pinned model downloads -> models/, own venv -> venv/, pinned pip
    requirements, import verification, install stamp. Re-running
    verifies the downloads against the stamp and does nothing when
    everything already matches.
    """
    root = Path(root)
    stamp_file = root / 'install-stamp.json'
    downloads = root / 'downloads'
    models = root / 'models'
    downloads.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    expected = {name: spec['sha256'] for name, spec in MODELS.items()}
    req_sha = digest(REQUIREMENTS) if REQUIREMENTS.is_file() else None
    if stamp_file.is_file():
        try:
            stamp = json.loads(stamp_file.read_text(encoding='utf-8'))
        except Exception:
            stamp = {}
        intact = stamp.get('models') == expected \
            and stamp.get('requirements_sha256') == req_sha
        if intact:
            for name, spec in MODELS.items():
                kept = downloads / (name + ('.zip' if spec['kind'] == 'zip'
                                            else '.onnx'))
                if kept.is_file() and digest(kept) != spec['sha256']:
                    intact = False
        if intact and venv_python(root).is_file():
            return {'installed': True, 'state': 'already-installed',
                    'root': str(root)}
    for name, spec in MODELS.items():
        kept = downloads / (name + ('.zip' if spec['kind'] == 'zip'
                                    else '.onnx'))
        if not (kept.is_file() and digest(kept) == spec['sha256']):
            data = _download(spec['url'], opener)
            sha = hashlib.sha256(data).hexdigest()
            if sha != spec['sha256']:
                raise ValueError(
                    '%s download SHA256 mismatch: got %s, pinned %s'
                    % (name, sha, spec['sha256']))
            kept.write_bytes(data)
        if spec['kind'] == 'zip':
            # buffalo_l.zip holds its .onnx files at the top level;
            # InsightFace wants them under models/buffalo_l/.
            target = models / name
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(kept.read_bytes())) as zf:
                zf.extractall(target)
        else:
            shutil.copyfile(kept, models / spec['file'])
    venv = root / 'venv'
    if not venv.exists():
        runner([sys.executable, '-m', 'venv', str(venv)], check=True)
    python = venv_python(root)
    _install_requirements(python, runner)
    verify_auditor_imports(python, runner)
    atomic(stamp_file, {'models': expected,
                        'requirements_sha256': req_sha,
                        'installed_at': time.time()})
    return {'installed': True, 'state': 'installed', 'root': str(root)}


def _onnxruntime_distributions(python, runner=subprocess.run):
    """The onnxruntime-family distribution names installed in
    the venv, lowercased ({'onnxruntime', 'onnxruntime-gpu'}
    in the worst case, one of them in any healthy one)."""
    probe = ('import importlib.metadata as m\n'
             'print("\\n".join(sorted({d.metadata["Name"].lower() '
             'for d in m.distributions()})))')
    result = runner([str(python), '-c', probe], capture_output=True,
                    text=True)
    if result.returncode != 0:
        return set()
    return {line.strip() for line in (result.stdout or '').splitlines()
            if line.strip().startswith('onnxruntime')}


def _drop_cpu_onnxruntime(python, runner=subprocess.run):
    """Uninstall the CPU onnxruntime distribution when present.

    The two distributions share the same package files, and
    pip's uninstall removes the files listed in the dropped
    distribution's RECORD -- which are those same shared
    paths. Dropping the CPU distribution AFTER the GPU one
    is installed therefore decapitates the GPU package (the
    PR #129 deploy failure: onnxruntime left with no
    __init__.py, verify failing on InferenceSession). The
    only safe order is: drop BEFORE the GPU install, and
    after any later drop, restore the GPU files (see
    _settle_onnxruntime). Returns True when a removal
    happened.
    """
    if 'onnxruntime' not in _onnxruntime_distributions(python, runner):
        return False
    runner([str(python), '-m', 'pip', 'uninstall', '-y',
            'onnxruntime'], check=True)
    return True


def _gpu_onnxruntime_pin():
    """The onnxruntime-gpu requirement line, read from the
    requirements file itself so the repair install below
    can never drift from the pin."""
    try:
        for line in REQUIREMENTS.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line.startswith('onnxruntime-gpu'):
                return line
    except OSError:
        pass
    return None


def _settle_onnxruntime(python, runner=subprocess.run):
    """Leave the venv's onnxruntime whole, GPU-owned.

    Runs after the requirements install. If a dependency
    dragged the CPU distribution in beside the GPU pin
    during the resolve, drop it -- and because that drop
    removes shared files (the #129 decapitation), follow it
    with a force-reinstall of the GPU pin so the package
    files on disk end as the GPU wheel's own. The same
    force-reinstall heals a venv a PREVIOUS bad drop
    already damaged: the InferenceSession probe below is
    the exact failure signature that damage leaves
    (metadata satisfied, files gone), and pip's
    already-satisfied check would otherwise skip the
    repair forever.
    """
    dropped = _drop_cpu_onnxruntime(python, runner)
    probe = runner([str(python), '-c',
                    'import onnxruntime as o; o.InferenceSession'],
                   capture_output=True, text=True)
    if not dropped and probe.returncode == 0:
        return
    pin = _gpu_onnxruntime_pin()
    if pin:
        runner([str(python), '-m', 'pip', 'install',
                '--disable-pip-version-check', '--force-reinstall',
                '--no-deps', pin], check=True)


def _install_requirements(python, runner=subprocess.run):
    """The auditor venv's pip phase, in the only safe order
    (PR #131): the CPU onnxruntime distribution comes out
    BEFORE the GPU pin goes in; the settle step after the
    install repairs any shared-file damage a same-resolve
    coexistence caused, or that a previous install left
    behind."""
    _drop_cpu_onnxruntime(python, runner)
    runner([str(python), '-m', 'pip', 'install',
            '--disable-pip-version-check', '-r', str(REQUIREMENTS)],
           check=True)
    _settle_onnxruntime(python, runner)


def verify_auditor_imports(python, runner=subprocess.run):
    # The GPU distribution assertion rides along (PR #129): if
    # a future requirements edit regresses the pin to the CPU
    # build, the install fails LOUD here instead of the face
    # swap silently going back to ~9 minutes a clip on CPU.
    probe = ('import cv2, onnxruntime, insightface, mediapipe; '
             'import importlib.metadata as m; '
             'm.version("onnxruntime-gpu"); '
             'print("auditor imports ok")')
    result = runner([str(python), '-c', probe], capture_output=True,
                    text=True)
    if result.returncode != 0:
        raise ValueError('auditor venv import verification failed: '
                         + (result.stderr or '')[-400:])


# ------------------------------------------------------------------ math

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


# Finger chains in MediaPipe's 21-landmark hand: (tip, reference
# joint); a finger is extended when its tip is clearly farther from
# the wrist than the reference joint. Thumb uses its IP joint and a
# smaller margin (it folds sideways, not back).
FINGER_CHAINS = ((8, 6, 1.12), (12, 10, 1.12), (16, 14, 1.12),
                 (20, 18, 1.12), (4, 3, 1.08))


def count_extended_fingers(landmarks):
    """Extended-finger count 0..5 from 21 (x, y) hand landmarks."""
    if not landmarks or len(landmarks) < 21:
        return None
    wrist = landmarks[0]
    count = 0
    for tip, ref, margin in FINGER_CHAINS:
        if _dist(landmarks[tip], wrist) > _dist(landmarks[ref], wrist) \
                * margin:
            count += 1
    return count


def nms(boxes, scores, iou_threshold=0.45):
    """Greedy NMS on xyxy boxes; returns kept indices. Pure python."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    kept = []
    while order:
        best = order.pop(0)
        kept.append(best)
        rest = []
        for i in order:
            a, b = boxes[best], boxes[i]
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            union = area_a + area_b - inter
            if union <= 0 or inter / union <= iou_threshold:
                rest.append(i)
        order = rest
    return kept


def decode_yolo(output, image_wh, conf_threshold=PERSON_CONFIDENCE,
                class_index=0):
    """YOLOv8/v11 ONNX output -> [(xyxy, score)] for one class.

    output is the raw [84, 8400]-shaped prediction sequence (rows:
    cx, cy, w, h in 640-letterbox pixels, then per-class scores).
    Letterbox geometry is recomputed from image_wh.
    """
    width, height = image_wh
    scale = min(640 / width, 640 / height)
    new_w, new_h = round(width * scale), round(height * scale)
    pad_x, pad_y = (640 - new_w) // 2, (640 - new_h) // 2
    rows = list(zip(*output))  # 8400 x 84
    boxes, scores = [], []
    for row in rows:
        score = row[4 + class_index]
        if score < conf_threshold:
            continue
        cx, cy, w, h = row[0], row[1], row[2], row[3]
        x1 = (cx - w / 2 - pad_x) / scale
        y1 = (cy - h / 2 - pad_y) / scale
        x2 = (cx + w / 2 - pad_x) / scale
        y2 = (cy + h / 2 - pad_y) / scale
        boxes.append((x1, y1, x2, y2))
        scores.append(float(score))
    kept = nms(boxes, scores)
    return [(boxes[i], scores[i]) for i in kept]


# ------------------------------------------------------------------ verdict

def decide(checks):
    """Pure verdict assembly. Returns (verdict, flags).

    checks keys (all optional; a missing/None value means the check
    could not be performed and is reported, never silently passed):
      faces           [{area_fraction, confidence, yaw, identity}]
                      identity = best LOO cosine for that face or None
      threshold       identity threshold in force
      persons         int | None
      arms, legs      int | None (pose-accounted limb counts)
      missing_limb    bool (an accountable limb region seen empty)
      pose_found      bool
      ratio           float | None
      ratio_applicable bool (legs + torso in frame)
      hands           [finger counts] | None ([] = ran, no hands)
      hands_expected  bool (a wrist is in frame and visible)
      head_mismatch   bool (frontal face vs back-facing pose cues)
    """
    flags = []
    failed = False
    threshold = checks.get('threshold', DEFAULT_THRESHOLD)
    faces = checks.get('faces') or []
    if faces:
        largest = max(faces, key=lambda f: f['area_fraction'])
        clear = [f for f in faces
                 if f['confidence'] >= MIN_FACE_CONFIDENCE
                 and (f['yaw'] is None or f['yaw'] <= MAX_YAW_DEGREES)
                 and f['area_fraction'] >= MIN_FACE_AREA_FRACTION]
        if clear:
            best = max(clear, key=lambda f: f['area_fraction'])
            if best['identity'] is None:
                flags.append('IDENTITY_UNVERIFIED')
            elif best['identity'] < threshold:
                flags.append('IDENTITY_MISMATCH')
                failed = True
        else:
            flags.append('IDENTITY_UNVERIFIED')
        substantial = [f for f in faces if f is not largest
                       and f['area_fraction']
                       >= largest['area_fraction']
                       * DUPLICATE_FACE_AREA_RATIO
                       and f['confidence'] >= MIN_FACE_CONFIDENCE]
        if substantial:
            flags.append('DUPLICATE_FACE')
            failed = True
        elif len(faces) > 1:
            flags.append('BACKGROUND_FACE')
    else:
        flags.append('NO_FACE')
    persons = checks.get('persons')
    if persons is None:
        flags.append('PERSON_UNVERIFIED')
    elif persons > 1:
        flags.append('EXTRA_PERSON')
        failed = True
    elif persons == 0:
        flags.append('PERSON_UNVERIFIED')
    if not checks.get('pose_found'):
        flags.append('POSE_UNVERIFIED')
    else:
        if checks.get('missing_limb'):
            flags.append('LIMB_UNACCOUNTED')
        if checks.get('head_mismatch'):
            flags.append('HEAD_ORIENTATION_MISMATCH')
    ratio = checks.get('ratio')
    if checks.get('ratio_applicable'):
        if ratio is None:
            flags.append('PROPORTION_UNVERIFIED')
        elif not (RATIO_BAND[0] <= ratio <= RATIO_BAND[1]):
            flags.append('PROPORTION_OUTLIER')
    hands = checks.get('hands')
    if hands is None:
        if checks.get('hands_expected'):
            flags.append('HANDS_UNVERIFIED')
    elif len(hands) > 2:
        flags.append('EXTRA_HAND')
        failed = True
    if failed:
        return 'FAIL', flags
    if flags:
        return 'FLAG', flags
    return 'PASS', flags


# ------------------------------------------------------------------ detectors

class Detectors:
    """All heavy models, lazily built. CPU only."""

    def __init__(self, root):
        self.root = Path(root)
        self._face_app = None
        self._yolo = None
        self._mp = None

    def faces(self, image):
        import insightface
        if self._face_app is None:
            self._face_app = insightface.app.FaceAnalysis(
                name='buffalo_l', root=str(self.root),
                providers=['CPUExecutionProvider'])
            self._face_app.prepare(ctx_id=-1, det_size=(640, 640))
        found = self._face_app.get(image)
        out = []
        for face in found:
            x1, y1, x2, y2 = (float(v) for v in face.bbox)
            yaw = None
            if getattr(face, 'pose', None) is not None:
                yaw = abs(float(face.pose[1]))
            out.append({'bbox': (x1, y1, x2, y2),
                        'confidence': float(face.det_score),
                        'yaw': yaw,
                        'embedding': [float(v)
                                      for v in face.normed_embedding]})
        return out

    def persons(self, image):
        import cv2
        import numpy as np
        import onnxruntime as ort
        if self._yolo is None:
            self._yolo = ort.InferenceSession(
                str(self.root / 'models' / 'yolo11n.onnx'),
                providers=['CPUExecutionProvider'])
        height, width = image.shape[:2]
        scale = min(640 / width, 640 / height)
        new_w, new_h = round(width * scale), round(height * scale)
        resized = cv2.resize(image, (new_w, new_h))
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (640 - new_w) // 2, (640 - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None]
        blob = blob.astype(np.float32) / 255.0
        output = self._yolo.run(None, {'images': blob})[0][0]
        return decode_yolo(output.tolist(), (width, height))

    def _mediapipe(self):
        if self._mp is None:
            import mediapipe as mp
            self._mp = mp
        return self._mp

    def pose(self, image_rgb):
        mp = self._mediapipe()
        with mp.solutions.pose.Pose(
                static_image_mode=True, model_complexity=2,
                min_detection_confidence=0.5) as pose:
            result = pose.process(image_rgb)
        if not result.pose_landmarks:
            return None
        return [(lm.x, lm.y, lm.visibility)
                for lm in result.pose_landmarks.landmark]

    def hands(self, image_rgb):
        mp = self._mediapipe()
        with mp.solutions.hands.Hands(
                static_image_mode=True, max_num_hands=4,
                min_detection_confidence=0.5) as hands:
            result = hands.process(image_rgb)
        if not result.multi_hand_landmarks:
            return []
        return [[(lm.x, lm.y) for lm in hand.landmark]
                for hand in result.multi_hand_landmarks]


# Pose landmark chains (MediaPipe 33-point topology), studio_audit
# convention: (shoulder, elbow, wrist) / (hip, knee, ankle).
ARM_CHAINS = ((11, 13, 15), (12, 14, 16))
LEG_CHAINS = ((23, 25, 27), (24, 26, 28))


def analyse_pose(landmarks):
    """Pose accounting from 33 (x, y, visibility) landmarks."""
    def vis(i):
        return landmarks[i][2]

    def in_frame(i):
        x, y = landmarks[i][0], landmarks[i][1]
        return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

    arms = legs = 0
    missing = False
    for chains, is_arm in ((ARM_CHAINS, True), (LEG_CHAINS, False)):
        for chain in chains:
            joint_vis = [vis(i) for i in chain]
            if all(v > POSE_VIS for v in joint_vis):
                if is_arm:
                    arms += 1
                else:
                    legs += 1
            elif vis(chain[0]) > POSE_VIS and in_frame(chain[0]) \
                    and all(in_frame(i) for i in chain[1:]) \
                    and all(vis(i) <= MISSING_LIMB_VIS
                            for i in chain[1:]):
                missing = True
    ratio = None
    ratio_applicable = False
    mid_shoulder = ((landmarks[11][0] + landmarks[12][0]) / 2,
                    (landmarks[11][1] + landmarks[12][1]) / 2)
    mid_hip = ((landmarks[23][0] + landmarks[24][0]) / 2,
               (landmarks[23][1] + landmarks[24][1]) / 2)
    leg_lengths = []
    for hip, knee, ankle in LEG_CHAINS:
        if in_frame(hip) and in_frame(ankle) and vis(hip) > 0.3 \
                and vis(ankle) > 0.3:
            leg_lengths.append(_dist(landmarks[hip][:2],
                                     landmarks[ankle][:2]))
    torso = _dist(mid_shoulder, mid_hip)
    if leg_lengths and torso > 0.02 and in_frame(23) and in_frame(24):
        ratio = round((sum(leg_lengths) / len(leg_lengths)) / torso, 3)
        ratio_applicable = True
    # Head-orientation disagreement: a head the pose model cannot see
    # facing forward (nose/eyes low visibility) while the shoulders
    # are clearly modelled. Combined with a frontal InsightFace face
    # by the caller -- the Exorcist pattern (face on a back-facing
    # torso).
    face_vis = [vis(i) for i in (0, 2, 5)]
    head_unseen = all(v < 0.3 for v in face_vis) \
        and vis(11) > POSE_VIS and vis(12) > POSE_VIS
    wrists_visible = any(vis(i) > POSE_VIS and in_frame(i)
                         for i in (15, 16))
    return {'arms': arms, 'legs': legs, 'missing_limb': missing,
            'ratio': ratio, 'ratio_applicable': ratio_applicable,
            'head_unseen': head_unseen, 'wrists_visible': wrists_visible}


# ------------------------------------------------------------------ refs

def refs_path(root, character):
    return Path(root) / 'refs' / (character.lower() + '.npz')


def load_refs(root, character):
    """(vectors, source_filenames) or None when no refs enrolled."""
    path = refs_path(root, character)
    if not path.is_file():
        return None
    import numpy as np
    data = np.load(path, allow_pickle=False)
    vectors = [[float(v) for v in row] for row in data['vectors']]
    sources = [str(s) for s in data['sources']]
    return vectors, sources


def build_refs(root, character, folder, detectors=None, progress=None):
    """Embed the largest face of every image in FOLDER -> refs npz.

    Also records one skin-stats row per accepted ref (the
    skin-drift gate's baseline, PR #122); a ref whose skin
    is unmeasurable carries a NaN row and is excluded from
    the baseline, never from the identity refs."""
    import cv2
    import numpy as np
    detectors = detectors or Detectors(root)
    folder = Path(folder)
    vectors, sources, skipped, skin_rows = [], [], [], []
    images = [p for p in sorted(folder.iterdir())
              if p.suffix.lower() in IMAGE_SUFFIXES]
    for index, image_path in enumerate(images):
        if progress:
            progress('building-refs', index, len(images))
        image = cv2.imread(str(image_path))
        if image is None:
            skipped.append(image_path.name)
            continue
        faces = detectors.faces(image)
        if not faces:
            skipped.append(image_path.name)
            continue
        best = max(faces, key=lambda f: (f['bbox'][2] - f['bbox'][0])
                   * (f['bbox'][3] - f['bbox'][1]))
        vectors.append(best['embedding'])
        sources.append(image_path.name)
        stats = skin_stats(image)
        skin_rows.append(stats if stats is not None
                         else [float('nan')] * 7)
    if not vectors:
        raise ValueError('no faces found in any reference image')
    target = refs_path(root, character)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, vectors=np.array(vectors, dtype=np.float32),
             sources=np.array(sources),
             skin=np.array(skin_rows, dtype=np.float32))
    return {'character': character, 'references': len(vectors),
            'skin_baseline_refs': sum(
                1 for row in skin_rows
                if not any(value != value for value in row)),
            'skipped': skipped, 'file': str(target)}


def identity_score(embedding, refs, audited_name):
    """Best cosine vs refs, leave-one-out by source file name."""
    if not refs:
        return None
    vectors, sources = refs
    best = None
    for vector, source in zip(vectors, sources):
        if source == audited_name:
            continue
        score = cosine(embedding, vector)
        if best is None or score > best:
            best = score
    return best


# ------------------------------------------------------------------ skin
# Skin-drift gate (PR #122, the anti-drift long-video
# pipeline): chained H3 segments inherit the previous
# segment's pixels, and the observed failure mode is skin
# texture/tone drift compounding link over link (clean ->
# leathery -> mottled -> cheetah print over a 139s chain).
# The gate compares a segment's skin-region statistics
# against the character's enrolled anchor refs and flags
# drift BEFORE the next link is generated from the drifted
# pixels. It sees tone/texture drift in skin regions only --
# identity remains the face checks' job, and non-skin drift
# is out of its view by design.
#
# A stats row is 7 numbers over the skin-masked pixels:
# [mean_L, mean_a, mean_b, std_L, std_a, std_b, texture]
# in CIELAB, texture = mean absolute Laplacian response
# (mottling/leather/cheetah all raise it; plastic
# over-smoothing lowers it). build_refs records one row per
# enrolled ref in the refs npz ('skin' key, NaN where a ref
# had no measurable skin); older npz files have no baseline
# and the gate reports 'no-baseline' rather than guessing.
SKIN_MIN_FRACTION = 0.005   # of frame pixels, to judge a frame
SKIN_MIN_PIXELS = 2000
# Flag thresholds. Calibrated by the 2026-12-30 walk of
# the 139s failure chain (PR #125): tone crossed 4.0 at
# ~22-27s in -- the ~25s bar -- and tone/spread climbed
# monotonically to ~6.5/~7.9, so those two stand as
# measured. The texture FLOOR was recalibrated in the
# same walk: baselines enroll from still photos (sharp
# micro-texture) while the gate only ever judges video
# frames, which are inherently smoother -- clean video
# frames read texture_ratio 0.41-0.51 against a stills
# baseline, so the original 0.55 floor condemned clean
# video by construction. The floor below sits under the
# measured clean band with headroom and still far above
# a true plastic collapse (micro-texture nearly gone,
# ratio ~0.1). The MAX side is medium-independent: drift
# ADDS texture energy, which reads high in any medium.
SKIN_TONE_Z_MAX = 4.0       # Lab-mean distance, anchor sigmas
SKIN_SPREAD_Z_MAX = 4.0     # std_L distance (mottling)
SKIN_TEXTURE_MAX = 1.8      # texture ratio vs anchor mean
SKIN_TEXTURE_MIN = 0.35     # video floor (see above)
SKIN_STD_FLOOR = 2.0        # Lab units; avoids sigma blowups


def skin_mask(image):
    """Boolean mask of skin-colored pixels: the classic
    YCrCb gate intersected with an HSV gate (either alone
    admits too much background)."""
    import cv2
    import numpy as np
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cr = ycrcb[:, :, 1].astype(np.int16)
    cb = ycrcb[:, :, 2].astype(np.int16)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2].astype(np.int16)
    return ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
            & (hue <= 25) & (sat >= 40) & (sat <= 255)
            & (val >= 60))


def skin_stats(image):
    """The 7-number skin stats row for one BGR frame, or
    None when the frame holds too little measurable skin."""
    import cv2
    import numpy as np
    mask = skin_mask(image)
    count = int(mask.sum())
    if count < SKIN_MIN_PIXELS or count < SKIN_MIN_FRACTION * mask.size:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab).astype(np.float32)
    # OpenCV Lab is L*255/100, a/b offset by 128; work in
    # true Lab units so distances read as perceptual steps.
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    pixels = lab[mask]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    texture = float(np.abs(
        cv2.Laplacian(gray, cv2.CV_32F))[mask].mean())
    return [float(pixels[:, 0].mean()), float(pixels[:, 1].mean()),
            float(pixels[:, 2].mean()), float(pixels[:, 0].std()),
            float(pixels[:, 1].std()), float(pixels[:, 2].std()),
            texture]


def skin_baseline(rows):
    """Aggregate per-ref stats rows into (mean, std, count),
    NaN rows excluded; None when no ref carried skin."""
    import numpy as np
    valid = [row for row in rows
             if row is not None and not any(
                 value != value for value in row)]
    if not valid:
        return None
    data = np.array(valid, dtype=np.float64)
    return data.mean(axis=0), data.std(axis=0), len(valid)


def load_skin_baseline(root, character):
    """The character's skin baseline from the refs npz, or
    None (no refs, or refs enrolled before baselines)."""
    path = refs_path(root, character)
    if not path.is_file():
        return None
    import numpy as np
    data = np.load(path, allow_pickle=False)
    if 'skin' not in data:
        return None
    return skin_baseline(
        [[float(v) for v in row] for row in data['skin']])


def skin_distances(stats, baseline):
    """(tone_z, spread_z, texture_ratio) for one frame's
    stats row against the baseline."""
    mean, std, _count = baseline
    floors = [SKIN_STD_FLOOR] * 6 + [max(1.0, mean[6] * 0.15)]
    tone = sum(((stats[i] - mean[i]) / max(std[i], floors[i])) ** 2
               for i in range(3)) ** 0.5
    spread = abs(stats[3] - mean[3]) / max(std[3], floors[3])
    ratio = stats[6] / mean[6] if mean[6] else 1.0
    return tone, spread, ratio


def evaluate_skin(frame_stats, baseline):
    """The gate verdict over sampled frames' stats rows
    (None rows = unmeasurable frames). Medians judge: one
    odd frame never condemns a segment, and a segment whose
    typical frame drifted always flags."""
    import numpy as np
    rows = [row for row in frame_stats if row is not None]
    report = {'frames_sampled': len(frame_stats),
              'frames_measurable': len(rows)}
    if baseline is None:
        return dict(report, status='no-baseline')
    if len(rows) * 2 < len(frame_stats) or not rows:
        return dict(report, status='unmeasurable')
    distances = [skin_distances(row, baseline) for row in rows]
    tone = float(np.median([d[0] for d in distances]))
    spread = float(np.median([d[1] for d in distances]))
    ratio = float(np.median([d[2] for d in distances]))
    report.update(tone_z=round(tone, 2), spread_z=round(spread, 2),
                  texture_ratio=round(ratio, 2),
                  per_frame=[dict(tone_z=round(d[0], 2),
                                  spread_z=round(d[1], 2),
                                  texture_ratio=round(d[2], 2))
                             for d in distances])
    flagged = (tone > SKIN_TONE_Z_MAX or spread > SKIN_SPREAD_Z_MAX
               or ratio > SKIN_TEXTURE_MAX or ratio < SKIN_TEXTURE_MIN)
    return dict(report, status='flag' if flagged else 'pass')


def skin_gate(root, character, video, frames=8):
    """Sample FRAMES frames evenly across VIDEO and judge
    their skin statistics against CHARACTER's enrolled
    baseline. The chain driver's per-segment gate."""
    import cv2
    baseline = load_skin_baseline(root, character)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        return {'status': 'error',
                'reason': 'could not open video: %s' % video}
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            return {'status': 'error',
                    'reason': 'video reports no frames: %s' % video}
        stats = []
        for index in range(frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES,
                        int(total * (index + 0.5) / frames))
            ok, frame = capture.read()
            stats.append(skin_stats(frame) if ok else None)
    finally:
        capture.release()
    return dict(evaluate_skin(stats, baseline),
                character=character, video=str(video),
                baseline_refs=baseline[2] if baseline else 0)


# ------------------------------------------------------------------ audit

def audit_image(path, character, refs, detectors, threshold,
                semantic_stage=None):
    import cv2
    entry = {'file': path.name, 'face_count': None,
             'identity_score': None, 'person_count': None,
             'limbs': {'arms': None, 'legs': None},
             'leg_torso_ratio': None, 'hands': [],
             'flags': [], 'verdict': 'FLAG'}
    image = cv2.imread(str(path))
    if image is None:
        entry['flags'] = ['UNDECODABLE']
        return entry
    height, width = image.shape[:2]
    image_area = float(width * height)
    checks = {'threshold': threshold}
    face_rows = []
    try:
        faces = detectors.faces(image)
        entry['face_count'] = len(faces)
        for face in faces:
            x1, y1, x2, y2 = face['bbox']
            score = identity_score(face['embedding'], refs, path.name)
            face_rows.append({
                'area_fraction': (x2 - x1) * (y2 - y1) / image_area,
                'confidence': face['confidence'], 'yaw': face['yaw'],
                'identity': score})
        if face_rows:
            scored = [f['identity'] for f in face_rows
                      if f['identity'] is not None]
            if scored:
                entry['identity_score'] = round(max(scored), 4)
    except Exception:
        entry['face_count'] = None
    checks['faces'] = face_rows
    try:
        found = detectors.persons(image)
        entry['person_count'] = len(found)
        checks['persons'] = len(found)
    except Exception:
        checks['persons'] = None
    pose_info = None
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        landmarks = detectors.pose(rgb)
        if landmarks:
            pose_info = analyse_pose(landmarks)
            checks['pose_found'] = True
            checks['missing_limb'] = pose_info['missing_limb']
            checks['ratio'] = pose_info['ratio']
            checks['ratio_applicable'] = pose_info['ratio_applicable']
            entry['limbs'] = {'arms': pose_info['arms'],
                              'legs': pose_info['legs']}
            entry['leg_torso_ratio'] = pose_info['ratio']
            frontal = any(f['confidence'] >= MIN_FACE_CONFIDENCE
                          and (f['yaw'] is None
                               or f['yaw'] <= 30.0)
                          for f in face_rows)
            checks['head_mismatch'] = bool(frontal
                                           and pose_info['head_unseen'])
            checks['hands_expected'] = pose_info['wrists_visible']
        else:
            checks['pose_found'] = False
            checks['hands_expected'] = False
    except Exception:
        checks['pose_found'] = False
        checks['hands_expected'] = False
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hand_rows = detectors.hands(rgb)
        counts = [count_extended_fingers(h) for h in hand_rows]
        entry['hands'] = [{'finger_count_extended': c} for c in counts]
        checks['hands'] = counts
    except Exception:
        entry['hands'] = []
        checks['hands'] = None
        checks.setdefault('hands_expected', True)
    verdict, flags = decide(checks)
    entry['flags'] = flags
    entry['verdict'] = verdict
    if semantic_stage is not None:
        # PR 3 semantic stage: a distinct section beside the
        # geometry verdict. SemanticStage.run never raises and
        # returns None only when the stage is disabled, in which
        # case the entry keeps its pre-PR-3 shape exactly.
        section = semantic_stage.run(path, character)
        if section is not None:
            entry['semantic'] = section
    return entry


def audit_folder(folder, character, out, root, threshold,
                 detectors=None, progress=None, semantic=True):
    detectors = detectors or Detectors(root)
    refs = load_refs(root, character)
    entries = []
    folder = Path(folder)
    images = [p for p in sorted(folder.iterdir())
              if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]
    # PR 3: one stage per folder run, so the VLM server (when
    # installed) starts once and is killed when the run ends. The
    # stage is built defensively: any failure to construct it
    # degrades to no stage at all, never to a broken audit.
    stage = None
    if semantic:
        try:
            from studio_audit_semantic import (SemanticStage,
                                               semantic_enabled)
            stage = SemanticStage(
                auditor_root=root,
                enabled=semantic_enabled())
        except Exception:
            stage = None
    try:
        for index, path in enumerate(images):
            if progress:
                progress('auditing', index, len(images))
            entries.append(audit_image(path, character, refs,
                                       detectors, threshold,
                                       semantic_stage=stage))
    finally:
        if stage is not None:
            stage.close()
    summary = {'total': len(entries),
               'PASS': sum(1 for e in entries if e['verdict'] == 'PASS'),
               'FLAG': sum(1 for e in entries if e['verdict'] == 'FLAG'),
               'FAIL': sum(1 for e in entries if e['verdict'] == 'FAIL')}
    ledger = {'tool': 'studio_auditor', 'version': 1,
              'character': character, 'threshold': threshold,
              'references': (len(refs[0]) if refs else 0),
              'generated_at': time.time(), 'summary': summary,
              'entries': entries}
    Path(out).write_text(json.dumps(ledger, indent=1), encoding='utf-8')
    return ledger


# ------------------------------------------------------------------ CLI

def _heavy_imports_available():
    try:
        import insightface  # noqa: F401
        import mediapipe  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _maybe_relaunch(argv, root):
    """Re-exec under the auditor venv when heavy deps are missing."""
    if os.environ.get('STUDIO_AUDITOR_VENV') == '1':
        return None
    if _heavy_imports_available():
        return None
    python = venv_python(root)
    if not python.is_file() or Path(sys.executable).resolve() \
            == python.resolve():
        return None
    env = dict(os.environ, STUDIO_AUDITOR_VENV='1')
    result = subprocess.run(
        [str(python), str(Path(__file__).resolve())] + argv, env=env)
    return result.returncode


def _arg(argv, name, default=None):
    if name in argv:
        return argv[argv.index(name) + 1]
    return default


def _emit_event(level, message, details=None):
    """Best-effort Studio events-log entry (component 'audit').

    Diagnostics() with its default directory is the same log the
    backend's LOG writes, so auditor events land in the Studio's
    Activity & logs view beside the generation events.
    """
    if Diagnostics is None:
        return
    try:
        Diagnostics().record(level, 'audit', message, details=details)
    except Exception:
        pass


class _NullActivity:
    """No-op twin of studio_audit_activity.Activity (--no-activity)."""

    def start(self):
        return self

    def update(self, **kwargs):
        pass

    def finish(self, **kwargs):
        pass


def _activity(root, kind, character, folder, enabled):
    if enabled and studio_audit_activity is not None:
        return studio_audit_activity.Activity(root, kind, character,
                                              folder)
    return _NullActivity()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    root = Path(_arg(argv, '--root') or default_root())
    track = '--no-activity' not in argv
    if argv[0] == 'install':
        print(json.dumps(install_auditor(root), indent=1))
        return 0
    if argv[0] == 'skin-gate':
        relaunch = _maybe_relaunch(argv, root)
        if relaunch is not None:
            return relaunch
        character = _arg(argv, '--character')
        video = _arg(argv, '--video')
        if not character or not video:
            print('skin-gate needs --character and --video')
            return 2
        frames = int(_arg(argv, '--frames', '8'))
        print(json.dumps(
            skin_gate(root, character, video, frames=frames),
            indent=1))
        return 0
    if argv[0] == 'build-refs':
        relaunch = _maybe_relaunch(argv, root)
        if relaunch is not None:
            return relaunch
        character = _arg(argv, '--character')
        folder = _arg(argv, '--from')
        if not character or not folder:
            print('build-refs needs --character and --from')
            return 2
        act = _activity(root, 'build-refs', character, folder, track)
        act.start()
        _emit_event('info', 'Audit started: building references for '
                            '%s from %s' % (character, folder))
        try:
            result = build_refs(
                root, character, folder,
                progress=lambda ph, d, t: act.update(phase=ph, done=d,
                                                     total=t))
        except Exception as exc:
            act.finish(error=exc)
            _emit_event('error', 'Audit failed: building references '
                                 'for %s' % character, str(exc))
            raise
        act.finish(summary={'references': result['references']})
        _emit_event('info', 'Audit finished: built %d references for '
                            '%s' % (result['references'], character))
        print(json.dumps(result, indent=1))
        return 0
    # audit: FOLDER --character NAME --out LEDGER [--threshold T]
    relaunch = _maybe_relaunch(argv, root)
    if relaunch is not None:
        return relaunch
    folder = argv[0]
    character = _arg(argv, '--character')
    out = _arg(argv, '--out')
    if not character or not out:
        print('audit needs a folder, --character and --out')
        return 2
    threshold = float(_arg(argv, '--threshold', DEFAULT_THRESHOLD))
    act = _activity(root, 'audit', character, folder, track)
    act.start()
    _emit_event('info', 'Audit started: %s in %s' % (character, folder))
    try:
        ledger = audit_folder(
            folder, character, out, root, threshold,
            progress=lambda ph, d, t: act.update(phase=ph, done=d,
                                                 total=t),
            semantic='--no-semantic' not in argv)
    except Exception as exc:
        act.finish(error=exc)
        _emit_event('error', 'Audit failed: %s in %s'
                             % (character, folder), str(exc))
        raise
    act.finish(summary=ledger['summary'])
    _emit_event('info', 'Audit finished: %s in %s -- PASS %d, FLAG %d, '
                        'FAIL %d' % (character, folder,
                                     ledger['summary']['PASS'],
                                     ledger['summary']['FLAG'],
                                     ledger['summary']['FAIL']))
    print(json.dumps(ledger['summary'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
