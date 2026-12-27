"""Face-correction post-pass for SDXL image jobs (PR #91).

The ADetailer/FaceDetailer mechanism (study report.md section
5.1 -- the single highest-value SDXL add-on in the study):
detect each face, crop it with margin, redraw the crop through
the same SDXL route at low denoise so the face is re-rendered
with real pixels, and feather-blend it back. A face that had
~80 px in a full-body frame comes back rendered at crop size;
identity is PRESERVED, not invented, because the redraw runs at
denoise 0.35 (the study's convergent sweet spot) with the
character trigger word in the detailer prompt -- a detailer
prompt without the trigger invents a generic face, which is
why the trigger is a first-class parameter here and lands in
the prompt VERBATIM.

Detection reuses the house's existing face detection -- the
auditor's InsightFace buffalo_l pass (studio_auditor.Detectors,
CPU, the auditor root's pack) -- exactly the detector the audit
gate already trusts. No new detector dependency is added.

This module is PIL-only at its core: detection and the redraw
are injected callables, so the crop/blend geometry is testable
in the bare CI posture. The adapter (studio_model_swap) wires
the real detector and an img2img redraw through the resident
SDXL pipeline's components.

Semantics:
  * No face found -> a clean no-op: the ORIGINAL image object
    is returned with report status 'no_face', stated on the
    job record -- never a silent pass and never a failure.
  * Multiple faces -> each is detailed, largest first, capped
    at MAX_FACES (a crowd shot's 5th face is not worth a 5th
    redraw; the cap and the faces found are both reported).
  * The redraw's output is resized back to the crop box before
    blending, whatever size the route returned.
"""
from PIL import Image, ImageFilter

# The study's convergent face-detailer settings (report.md
# 5.1): denoise 0.35 sweet spot for identity-keeping, crop
# margin around the detected box, inpaint-style feathering.
DEFAULT_DENOISE = 0.35
MAX_FACES = 4
MARGIN_FRACTION = 0.35
MIN_MARGIN_PX = 16
# The face-only prompt tail the study prescribes for the
# detailer tab; the job's trigger word is prepended VERBATIM
# ahead of it (see detail_prompt).
FACE_PROMPT_TAIL = 'detailed face, natural skin texture, ' \
                   'symmetrical eyes'


def detail_prompt(trigger=None, prompt=None):
    """The detailer prompt: the job-supplied character trigger
    word VERBATIM (never normalized, never re-cased -- the
    LoRA answers to its exact token), then the job's own
    detailer prompt if it supplied one, else the study's
    face-only tail."""
    parts = []
    if trigger:
        parts.append(trigger)
    parts.append(prompt if prompt else FACE_PROMPT_TAIL)
    return ', '.join(parts)


def expand_box(bbox, width, height):
    """A detected (x1, y1, x2, y2) grown by the margin and
    clamped to the image: the crop the redraw sees. The redraw
    needs context (hairline, jaw, neck) or the blend seam sits
    on the face itself."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    margin = max(MIN_MARGIN_PX,
                 MARGIN_FRACTION * max(x2 - x1, y2 - y1))
    return (max(0, int(x1 - margin)), max(0, int(y1 - margin)),
            min(width, int(x2 + margin)),
            min(height, int(y2 + margin)))


def _feather_mask(size, feather):
    """A white mask inset by `feather` px and Gaussian-blurred:
    full strength at the crop's heart, fading at its edges, so
    the redrawn face pastes without a visible seam."""
    mask = Image.new('L', size, 0)
    inner = Image.new('L', (max(1, size[0] - 2 * feather),
                            max(1, size[1] - 2 * feather)), 255)
    mask.paste(inner, (feather, feather))
    return mask.filter(ImageFilter.GaussianBlur(feather / 2.0))


def detail_faces(image, redraw, prompt, denoise=DEFAULT_DENOISE,
                 detector=None, max_faces=MAX_FACES, seed=None,
                 parsing=None):
    """Run the pass over one PIL image.

    redraw(crop_image, prompt, denoise, seed) -> PIL image (any
    size; resized to the crop here). detector(image) ->
    [{'bbox': (x1, y1, x2, y2)}, ...] (the auditor Detectors
    shape); detector=None uses the house detector (lazy).
    parsing(crop_image) -> a PIL 'L' face mask at the crop's
    size, or None (studio_face_parsing's callable): when a
    crop's mask comes back, the blend mask for that crop is
    the feather mask INTERSECTED with the parsing mask, so
    the redraw lands only where the parsing says face and
    the seam follows the jawline; parsing=None (the default,
    and the posture whenever the component is not installed)
    is today's rectangular feather, byte-identical.
    Returns (image, report): the ORIGINAL object untouched when
    no face is found; otherwise a new composited image and a
    report {'status': 'detailed', 'faces_found': n,
    'faces_detailed': m, 'denoise': d, 'boxes': [...]}. On
    the parsing surface the report also carries 'mask':
    'parsing' when at least one crop actually blended through
    a parsing mask, else 'feather'.
    """
    if detector is None:
        detector = house_detector()
    faces = detector(image) or []
    report = {'status': 'no_face', 'faces_found': len(faces),
              'faces_detailed': 0, 'denoise': denoise,
              'boxes': []}
    if parsing is not None:
        # The mask field exists only on the parsing surface:
        # with parsing=None the report is exactly the pre-#106
        # shape, as the side-by-side law requires.
        report['mask'] = 'feather'
    if not faces:
        return image, report
    faces = sorted(
        faces,
        key=lambda f: (f['bbox'][2] - f['bbox'][0])
        * (f['bbox'][3] - f['bbox'][1]),
        reverse=True)[:max_faces]
    out = image.copy()
    width, height = out.size
    for i, face in enumerate(faces):
        box = expand_box(face['bbox'], width, height)
        crop = out.crop(box)
        result = redraw(crop, prompt, denoise,
                        None if seed is None else seed + i)
        if result.size != crop.size:
            result = result.resize(crop.size, Image.LANCZOS)
        feather = max(2, min(crop.size) // 16)
        mask = _feather_mask(crop.size, feather)
        if parsing is not None:
            parsed = parsing(crop)
            if parsed is not None:
                if parsed.size != crop.size:
                    parsed = parsed.resize(crop.size,
                                            Image.NEAREST)
                from PIL import ImageChops
                mask = ImageChops.darker(mask, parsed)
                report['mask'] = 'parsing'
        out.paste(result, (box[0], box[1]), mask)
        report['boxes'].append([box[0], box[1], box[2], box[3]])
    report['status'] = 'detailed'
    report['faces_detailed'] = len(report['boxes'])
    return out, report


def house_detector():
    """The house face detector as a callable: the auditor's
    InsightFace buffalo_l Detectors over a temp-file round trip
    (its faces() consumes a cv2 array; the temp file keeps this
    module numpy/cv2-free at its own surface). Lazy everything:
    importing this module never touches the stack."""
    def detect(image):
        import tempfile, os
        from pathlib import Path
        from studio_auditor import Detectors
        from studio_model_swap import auditor_root
        fd, name = tempfile.mkstemp(suffix='.png')
        os.close(fd)
        try:
            image.save(name)
            import cv2
            array = cv2.imread(name)
            if array is None:
                return []
            return Detectors(auditor_root()).faces(array)
        finally:
            try:
                Path(name).unlink()
            except OSError:
                pass
    return detect
