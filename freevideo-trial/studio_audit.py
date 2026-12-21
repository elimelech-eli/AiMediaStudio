"""Local audit gate for generated Studio images.

Eli's reject triage kept paying full agent audits for images a machine
could have condemned in a second (two heads, a third hand). After an
image job completes, Studio now runs a cheap CPU-only detector pass and
stores the result on the job's media metadata as ``media['audit']``:

    status      "ok" | "unavailable" | "audit_error"
    backend     "mediapipe" | "opencv" | None
    faces       int | None     detected face/head count
    persons     int | None     detected person count
    hands       int | None     detected hand count
    hand_landmarks  [int] | None   landmarks per detected hand
    arms, legs  int | None     pose limb counts (mediapipe backend)
    confidence  float | None   lowest detector confidence behind the
                               counts (0..1); None when nothing ran
    flags       [str]          anomaly flags, never quality verdicts:
                               MULTI_FACE, NO_FACE, EXTRA_HAND,
                               EXTRA_PERSON, EXTRA_LIMB,
                               HAND_LANDMARKS_INCOMPLETE, UNVERIFIED
    identity    dict | absent  face-embedding scores vs every enabled
                               character profile (studio_identity);
                               present only when profiles are
                               configured. Flags: IDENTITY_SUSPECT,
                               IDENTITY_UNVERIFIED, NO_FACE (explicitly
                               not a failure -- back/profile shots
                               legitimately hide the face).
    summary     str            "no anomalies detected" only when every
                               check actually ran; otherwise the report
                               says what is unverified, never "clean"

The gate FLAGS ONLY. It never deletes, blocks, or re-runs media, and a
detector failure is reported as ``audit_error`` -- probing must never
fail a job (same contract as studio_media). Detectors miscount:
occluded hands hide, profile faces vanish. Identity, photorealism and
taste stay with Nyxie's audit and Eli's ruling; this gate exists to
kill the obvious anatomy catastrophes for free before an agent looks.

Backends, tried in order (first importable wins):
  1. mediapipe legacy solutions (face_detection, hands, pose) -- the
     only backend that sees hands/fingers and limbs. Optional: used
     automatically when the package is importable; not installed by
     Install-Studio.ps1 because its numpy pin can fight the engine env.
  2. opencv Haar cascades (face count only; hands/pose/persons are
     reported UNVERIFIED). Installed by the optional, non-fatal
     requirements-audit.txt step in Install-Studio.ps1.
  3. none -- every count is None, status "unavailable", flags
     ["UNVERIFIED"]. The report is still written.

Configuration: enabled by default for still images. Disable with the
environment variable STUDIO_AUDIT_GATE=off (or 0/false/no), or per call
with audit_image(..., enabled=False) / probe_media(..., audit=False).
CPU only, no GPU, no model downloads at runtime; it runs inside the
existing completion path, so the thermal governor is untouched.
"""
import os
from pathlib import Path

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}

# Below this detector confidence a count is treated as unverified.
MIN_CONFIDENCE = 0.5
# MediaPipe hands always emit 21 landmarks per hand when the hand is
# fully modelled; fewer means the hand was only partially resolved.
FULL_HAND_LANDMARKS = 21


def gate_enabled():
    """Master switch: STUDIO_AUDIT_GATE env, default on."""
    value = os.environ.get('STUDIO_AUDIT_GATE', 'on').strip().lower()
    return value not in ('off', '0', 'false', 'no')


def empty_report():
    return {'status': 'unavailable', 'backend': None, 'faces': None,
            'persons': None, 'hands': None, 'hand_landmarks': None,
            'arms': None, 'legs': None, 'confidence': None,
            'flags': ['UNVERIFIED'],
            'summary': 'audit unavailable: no detector backend installed'}


def build_report(counts, backend):
    """Flags from raw detector counts. Pure function; never raises.

    counts keys: faces, persons, hands, hand_landmarks (list), arms,
    legs, confidence. Any count may be None (= detector did not cover
    that check) -- uncovered checks are flagged UNVERIFIED, never
    silently passed.
    """
    report = empty_report()
    report['status'] = 'ok'
    report['backend'] = backend
    for key in ('faces', 'persons', 'hands', 'hand_landmarks',
                'arms', 'legs', 'confidence'):
        if key in counts:
            report[key] = counts[key]
    confidence = report['confidence']
    if confidence is not None and confidence < MIN_CONFIDENCE:
        report['flags'] = ['UNVERIFIED']
        report['summary'] = ('detector confidence %.2f below %.2f: '
                             'counts unverified' % (confidence, MIN_CONFIDENCE))
        return report
    flags = []
    faces, persons = report['faces'], report['persons']
    hands, arms, legs = report['hands'], report['arms'], report['legs']
    if faces is not None:
        if faces > 1:
            flags.append('MULTI_FACE')
        elif faces == 0:
            flags.append('NO_FACE')
    if persons is not None and persons > 1:
        flags.append('EXTRA_PERSON')
    if hands is not None and hands > 2:
        flags.append('EXTRA_HAND')
    landmarks = report['hand_landmarks']
    if landmarks and any(n < FULL_HAND_LANDMARKS for n in landmarks):
        flags.append('HAND_LANDMARKS_INCOMPLETE')
    if (arms is not None and arms > 2) or (legs is not None and legs > 2):
        flags.append('EXTRA_LIMB')
    uncovered = [name for name, value in
                 (('faces', faces), ('persons', persons), ('hands', hands),
                  ('arms', arms), ('legs', legs)) if value is None]
    if uncovered:
        flags.append('UNVERIFIED')
    report['flags'] = flags
    if flags == []:
        report['summary'] = 'no anomalies detected'
    elif flags == ['UNVERIFIED']:
        report['summary'] = ('unverified checks: ' + ', '.join(uncovered)
                             + ' (backend %s does not cover them)' % backend)
    else:
        parts = list(flags)
        if 'UNVERIFIED' in parts:
            parts.remove('UNVERIFIED')
            report['summary'] = ('flags: ' + ', '.join(parts)
                                 + '; also unverified: ' + ', '.join(uncovered))
        else:
            report['summary'] = 'flags: ' + ', '.join(parts)
    return report


# ---------------------------------------------------------------- backends

def _mediapipe_backend(image_path):
    """Counts via MediaPipe legacy solutions. ImportError if absent."""
    import mediapipe as mp
    import cv2
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError('undecodable image')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    counts = {'confidence': 1.0}
    confidences = []
    with mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=MIN_CONFIDENCE) as det:
        result = det.process(rgb)
        detections = result.detections or []
        counts['faces'] = len(detections)
        confidences += [d.score[0] for d in detections]
    with mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=6,
            min_detection_confidence=MIN_CONFIDENCE) as det:
        result = det.process(rgb)
        hands = result.multi_hand_landmarks or []
        counts['hands'] = len(hands)
        counts['hand_landmarks'] = [len(h.landmark) for h in hands]
    with mp.solutions.pose.Pose(
            static_image_mode=True,
            min_detection_confidence=MIN_CONFIDENCE) as det:
        result = det.process(rgb)
        if result.pose_landmarks:
            counts['persons'] = 1
            # Pose gives one skeleton: 2 arms + 2 legs by construction,
            # so limb *visibility* is the sanity signal, not a count.
            vis = [lm.visibility for lm in result.pose_landmarks.landmark]
            limbs = [(11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)]
            visible = sum(1 for limb in limbs
                          if all(vis[i] > MIN_CONFIDENCE for i in limb))
            counts['arms'] = sum(1 for limb in limbs[:2]
                                 if all(vis[i] > MIN_CONFIDENCE for i in limb))
            counts['legs'] = sum(1 for limb in limbs[2:]
                                 if all(vis[i] > MIN_CONFIDENCE for i in limb))
            _ = visible
        else:
            counts['persons'] = 0
    if confidences:
        counts['confidence'] = min(confidences)
    return counts


def _opencv_backend(image_path):
    """Face count via OpenCV Haar cascades. Other checks uncovered."""
    import cv2
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError('undecodable image')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise ValueError('haar cascade unavailable')
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(30, 30))
    return {'faces': int(len(faces)), 'confidence': None}


_BACKENDS = (('mediapipe', _mediapipe_backend), ('opencv', _opencv_backend))


def detect(image_path, backends=None):
    """Run the first importable backend. Returns (counts, backend)."""
    for name, fn in (backends or _BACKENDS):
        try:
            return fn(image_path), name
        except ImportError:
            continue
    return None, None


def audit_image(path, enabled=None, backends=None, intended_profile=None):
    """Audit one image file. Never raises; errors become audit_error.

    When identity profiles are configured (studio_identity), the
    report also gains an ``identity`` section scoring the face against
    every enabled profile; ``intended_profile`` is the profile the job
    meant to depict, when it specified one. Identity is skipped
    entirely when no profile config exists, so the anatomy gate's
    behaviour is unchanged on installs that never enroll anyone.
    """
    report = empty_report()
    try:
        if enabled is None:
            enabled = gate_enabled()
        if not enabled:
            report['summary'] = 'audit gate disabled'
            return report
        target = Path(path)
        if not target.is_file():
            report['status'] = 'audit_error'
            report['summary'] = 'audit error: file not found'
            return report
        counts, backend = detect(target, backends=backends)
        if counts is not None:
            report = build_report(counts, backend)
    except Exception as exc:  # fail-closed: report, never crash the job
        report = empty_report()
        report['status'] = 'audit_error'
        report['flags'] = ['UNVERIFIED']
        report['summary'] = 'audit error: %s' % exc
        return report
    try:
        from studio_identity import find_config, identity_report
        if find_config() is not None:
            report['identity'] = identity_report(
                target, intended=intended_profile)
    except Exception:
        pass
    return report
