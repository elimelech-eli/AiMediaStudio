"""Semantic stage for the PC auditor (Pluggable Models PR 3).

The auditor (studio_auditor) proves geometry: face/person counts,
pose-accounted limbs, finger counts, proportions, and face-embedding
identity. It cannot prove MEANING -- that Nyxie's tongue is actually
forked, that Vexia's tail roots at her tailbone, that a trait the
locked spec demands is visibly present. This module adds that stage:
a small local vision-language model answers the per-character audit
checklist, one yes / no / unverifiable per item, and the answers are
merged into the audit record as a distinct ``semantic`` section
beside the geometry verdict (the geometry verdict itself is NOT
changed by this stage; consumers of verdict/flags see exactly what
they saw before, plus the new section when it ran).

Checklist data, never code: questions come from audit-checklists.json
(beside this file, or $STUDIO_AUDIT_CHECKLISTS) -- a mapping of
character name to items ``{"key": ..., "question": ...}``. Adding or
rewording a character's checklist is a data edit; no question text
for any specific character lives in this module. A character with no
checklist gets an ``unavailable`` section, never invented questions.

The model: catalog id ``audit-vlm-qwen25-3b`` (Qwen2.5-VL 3B
Instruct, GGUF Q4_K_M + Q8_0 mmproj, pinned in studio_models like
every other plugin and downloaded through the same catalog flow --
which since the Downloads PR means the detached worker). It is
marked role='audit' in the catalog: no generation surface selects
it, Models.select() refuses it, and its adapter key is deliberately
NOT registered with the swap protocol, so a generation job naming
it fails clean instead of loading anything.

Residency decision (the PR 3 contract): the VLM does NOT join
ModelResidency and never touches the GPU. It runs as a short-lived
llama.cpp server subprocess on CPU (the same runtime build the
chat vision route already forces to CPU mode), started when an
audit first needs it and killed when the audit run ends. Audits
run after generation completes, and a CPU process cannot contend
for VRAM at all, so the one-resident rule for generation models
is untouched by construction. Footprint: ~2.6 GiB of weights in
system RAM (1.93 GiB Q4_K_M + 0.84 GiB projector) plus KV cache --
call it ~4 GiB RAM, 0 MiB VRAM. GPU bursts were rejected: they
would put a second tenant on the 8GB card for a stage whose whole
job is to be ignorable when absent.

Degradation is the contract, mirroring studio_media/studio_library:
this module NEVER raises into the audit. Not installed, no
checklist, server missing, malformed answers, runner crash -- each
lands as a section with status unavailable/error and the geometry
audit proceeds exactly as it did before PR 3. Disable entirely
with STUDIO_AUDIT_SEMANTIC=off (or 0/false/no).
"""
import base64, json, os, socket, subprocess, time, urllib.request
from pathlib import Path

MODEL_ID = 'audit-vlm-qwen25-3b'
ANSWERS = ('yes', 'no', 'unverifiable')
_MIME = {'.png': 'image/png', '.jpg': 'image/jpeg',
         '.jpeg': 'image/jpeg', '.webp': 'image/webp',
         '.bmp': 'image/bmp'}


def semantic_enabled():
    """Master switch: STUDIO_AUDIT_SEMANTIC env, default on."""
    value = os.environ.get('STUDIO_AUDIT_SEMANTIC', 'on') \
        .strip().lower()
    return value not in ('off', '0', 'false', 'no')


# ------------------------------------------------------------------
# checklist data

def checklists_path():
    env = os.environ.get('STUDIO_AUDIT_CHECKLISTS')
    if env:
        return Path(env)
    return Path(__file__).resolve().with_name('audit-checklists.json')


def load_checklists(path=None):
    """{character_lower: [{key, question}, ...]} from the data file.

    Tolerant by design: a missing or malformed file yields {} (the
    stage then reports unavailable per character), malformed items
    are skipped, and keys starting with '_' are documentation, not
    characters.
    """
    path = Path(path) if path is not None else checklists_path()
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for name, items in data.items():
        if not isinstance(name, str) or name.startswith('_') \
                or not isinstance(items, list):
            continue
        cleaned = []
        for item in items:
            if isinstance(item, dict) and item.get('key') \
                    and item.get('question'):
                cleaned.append({'key': str(item['key']),
                                'question': str(item['question'])})
        if cleaned:
            out[name.strip().lower()] = cleaned
    return out


def checklist_for(character, checklists=None):
    """The checklist items for CHARACTER (case-insensitive) or None."""
    if not character:
        return None
    if checklists is None:
        checklists = load_checklists()
    return checklists.get(character.strip().lower())


# ------------------------------------------------------------------
# prompt + answer parsing (pure)

def build_prompt(character, items):
    """One prompt, all questions, strict-JSON answer demand.

    Built entirely from the checklist data: the keys and question
    texts are the data file's, so rewording a checklist rewords
    the prompt with no code change.
    """
    lines = [
        'You are auditing a generated image of %s against her '
        'locked specification.' % character,
        'Look at the image and answer each question below with '
        'exactly one of: yes, no, unverifiable.',
        'Use "unverifiable" when the relevant body part or detail '
        'is not visible or cannot be judged from this image; never '
        'guess.',
        'Reply with ONLY a JSON object mapping each key to its '
        'answer, and no other text. Example: {"key_one": "yes", '
        '"key_two": "unverifiable"}',
        '',
        'Questions:',
    ]
    for item in items:
        lines.append('- "%s": %s' % (item['key'], item['question']))
    return '\n'.join(lines)


_UNVERIFIABLE_TOKENS = ('unverifiable', 'cannot', 'can not',
                        'not visible', 'unclear', 'unknown',
                        'unsure', "can't tell", 'cant tell')


def _coerce(value):
    if not isinstance(value, str):
        return 'unverifiable'
    text = value.strip().lower()
    if any(token in text for token in _UNVERIFIABLE_TOKENS):
        return 'unverifiable'
    if text.startswith('yes') or text in ('y', 'true', 'present',
                                          'visible'):
        return 'yes'
    if text.startswith('no') or text in ('n', 'false', 'absent',
                                         'missing'):
        return 'no'
    return 'unverifiable'


def parse_answers(text, keys):
    """{key: yes|no|unverifiable} from the model's raw reply.

    The model is asked for a bare JSON object, but small VLMs wrap
    it in prose or fences; the first balanced {...} block is what
    counts. Anything unparseable, missing, or off-vocabulary maps
    to 'unverifiable' -- a shrug is data, a fabricated yes/no is
    not. Unknown keys in the reply are ignored.
    """
    answers = {key: 'unverifiable' for key in keys}
    if not isinstance(text, str):
        return answers
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end <= start:
        return answers
    try:
        parsed = json.loads(text[start:end + 1])
    except ValueError:
        return answers
    if not isinstance(parsed, dict):
        return answers
    for key in keys:
        if key in parsed:
            answers[key] = _coerce(parsed[key])
    return answers


# ------------------------------------------------------------------
# install resolution

def resolve_install(models_root=None, auditor_root=None):
    """(model_path, projector_path) for the audit VLM, or None.

    Reads the catalog install record (registry.json) under the
    models root -- the same on-disk truth Models itself keeps --
    so the standalone auditor CLI finds the model without a backend
    process. The models root defaults to the sibling of the auditor
    root under media-workspaces (the layout Models and the auditor
    already share). $STUDIO_AUDIT_VLM_MODEL / _PROJECTOR name the
    files directly when set (runner scripts, tests).
    """
    model = os.environ.get('STUDIO_AUDIT_VLM_MODEL')
    projector = os.environ.get('STUDIO_AUDIT_VLM_PROJECTOR')
    if model and projector:
        pair = (Path(model), Path(projector))
        return pair if all(p.is_file() for p in pair) else None
    if models_root is None:
        if auditor_root is not None:
            models_root = Path(auditor_root).parent / 'models'
        else:
            try:
                from studio_auditor import default_root
                models_root = default_root().parent / 'models'
            except Exception:
                return None
    models_root = Path(models_root)
    try:
        registry = json.loads(
            (models_root / 'registry.json').read_text(
                encoding='utf-8'))
    except (OSError, ValueError):
        return None
    record = (registry.get('installed') or {}).get(MODEL_ID)
    if not record or not record.get('path'):
        return None
    model_path = Path(record['path'])
    try:
        from studio_models import CATALOG
        projector_name = CATALOG[MODEL_ID].get('projector')
    except Exception:
        projector_name = None
    if not projector_name:
        return None
    projector_path = model_path.parent / projector_name
    if model_path.is_file() and projector_path.is_file():
        return model_path, projector_path
    return None


# ------------------------------------------------------------------
# llama.cpp runner (the weight boundary)

def default_server_exe():
    """The conversation engine's CPU llama-server build, or None.

    The chat vision route already runs this exact runtime in CPU
    mode (studio-chat-worker.cjs forces setMode('cpu') for vision);
    the audit stage reuses the installed binary rather than adding
    a second runtime to provision. $STUDIO_LLAMA_SERVER overrides.
    """
    env = os.environ.get('STUDIO_LLAMA_SERVER')
    if env:
        return Path(env) if Path(env).is_file() else None
    name = 'llama-server.exe' if os.name == 'nt' else 'llama-server'
    candidate = (Path(__file__).resolve().parent.parent
                 / 'conversation-engine' / 'runtime' / 'cpu' / name)
    return candidate if candidate.is_file() else None


def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class LlamaCppVlmRunner:
    """Callable (image_path, prompt) -> raw reply text.

    Owns one llama-server subprocess: started lazily on first use,
    CPU only (-ngl 0 -- the residency decision in the module
    docstring), killed by close(). The server speaks the OpenAI
    chat-completions shape llama.cpp serves; the image rides as a
    base64 data URL, exactly as the chat vision route sends it.
    popen/urlopen are injectable so tests drive the real runner
    logic against a fake server boundary -- the model weights are
    the only thing ever stubbed.
    """

    def __init__(self, model, projector, exe=None, popen=None,
                 urlopen=None, startup_timeout=180.0, port=None):
        self.model = Path(model)
        self.projector = Path(projector)
        self.exe = Path(exe) if exe is not None \
            else default_server_exe()
        self.popen = popen or subprocess.Popen
        self.urlopen = urlopen or urllib.request.urlopen
        self.startup_timeout = startup_timeout
        self.port = port
        self.process = None
        self.base = None

    def command(self):
        return [str(self.exe), '--model', str(self.model),
                '--mmproj', str(self.projector),
                '--host', '127.0.0.1', '--port', str(self.port),
                '-ngl', '0', '--ctx-size', '4096']

    def start(self):
        if self.process is not None:
            return
        if self.exe is None or not Path(self.exe).is_file():
            raise RuntimeError(
                'llama.cpp server not found (conversation-engine '
                'CPU runtime is not installed); the audit VLM '
                'cannot run')
        if self.port is None:
            self.port = _free_port()
        self.base = 'http://127.0.0.1:%d' % self.port
        self.process = self.popen(
            self.command(), stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    'llama.cpp server exited during startup '
                    '(code %s)' % self.process.returncode)
            try:
                with self.urlopen(self.base + '/health',
                                  timeout=5) as response:
                    if response.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError('llama.cpp server did not become ready '
                           'within %.0fs' % self.startup_timeout)

    def __call__(self, image_path, prompt):
        self.start()
        image_path = Path(image_path)
        mime = _MIME.get(image_path.suffix.lower(), 'image/png')
        data_url = 'data:%s;base64,%s' % (
            mime, base64.b64encode(
                image_path.read_bytes()).decode('ascii'))
        body = json.dumps({
            'model': MODEL_ID,
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'image_url',
                 'image_url': {'url': data_url}}]}],
            'temperature': 0, 'max_tokens': 512}).encode('utf-8')
        request = urllib.request.Request(
            self.base + '/v1/chat/completions', data=body,
            headers={'Content-Type': 'application/json'})
        with self.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode('utf-8'))
        choices = payload.get('choices') or []
        if not choices:
            raise RuntimeError('VLM server returned no choices')
        return (choices[0].get('message') or {}).get('content') or ''

    def close(self):
        if self.process is not None:
            try:
                self.process.terminate()
            except Exception:
                pass
            self.process = None


# ------------------------------------------------------------------
# the stage

def _section(status, **extra):
    section = {'status': status, 'model': MODEL_ID,
               'answers': [], 'mismatches': []}
    section.update(extra)
    return section


def semantic_section(image_path, character, runner=None,
                     checklists=None, models_root=None,
                     auditor_root=None, enabled=None):
    """The semantic section for one image. NEVER raises.

    runner is the weight boundary: a callable (image_path, prompt)
    -> raw reply text. Without one, the runner is built from the
    catalog install (resolve_install) and closed when done; a
    caller running a whole folder should use SemanticStage so the
    server starts once, not per image.
    """
    if enabled is None:
        enabled = semantic_enabled()
    if not enabled:
        return _section('disabled')
    own_runner = None
    try:
        items = checklist_for(character, checklists)
        if not items:
            return _section(
                'unavailable',
                reason='no audit checklist for character %r'
                       % (character,))
        if runner is None:
            install = resolve_install(models_root=models_root,
                                      auditor_root=auditor_root)
            if install is None:
                return _section(
                    'unavailable',
                    reason='audit VLM %s is not installed; install '
                           'it in Settings -> Models' % MODEL_ID)
            own_runner = runner = LlamaCppVlmRunner(*install)
        text = runner(image_path, build_prompt(character, items))
        parsed = parse_answers(text, [item['key'] for item in items])
        answers = [{'key': item['key'],
                    'question': item['question'],
                    'answer': parsed[item['key']]} for item in items]
        return _section(
            'ok', character=character, answers=answers,
            mismatches=[a['key'] for a in answers
                        if a['answer'] == 'no'],
            unverifiable=[a['key'] for a in answers
                          if a['answer'] == 'unverifiable'])
    except Exception as exc:
        return _section('error', error=str(exc)[:500])
    finally:
        if own_runner is not None:
            own_runner.close()


class SemanticStage:
    """One audit run's semantic stage (studio_auditor's handle).

    Resolves the checklist set and the VLM runner lazily, reuses
    the runner across every image of a folder audit, and closes it
    at the end of the run. run() returns the section dict, or None
    when the stage is disabled (kill switch / --no-semantic), in
    which case the audit record carries no semantic key at all --
    the pre-PR-3 shape, bit for bit.
    """

    def __init__(self, auditor_root=None, enabled=True, runner=None,
                 checklists=None, models_root=None):
        self.auditor_root = auditor_root
        self.enabled = enabled
        self._runner = runner
        self._runner_built = runner is not None
        self._checklists = checklists
        self.models_root = models_root

    def _get_checklists(self):
        if self._checklists is None:
            self._checklists = load_checklists()
        return self._checklists

    def _get_runner(self):
        if not self._runner_built:
            self._runner_built = True
            install = resolve_install(
                models_root=self.models_root,
                auditor_root=self.auditor_root)
            if install is not None:
                self._runner = LlamaCppVlmRunner(*install)
        return self._runner

    def run(self, image_path, character):
        if not self.enabled:
            return None
        return semantic_section(
            image_path, character, runner=self._get_runner(),
            checklists=self._get_checklists(),
            models_root=self.models_root,
            auditor_root=self.auditor_root, enabled=True)

    def close(self):
        if self._runner is not None:
            self._runner.close()
