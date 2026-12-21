"""Single path resolution for AiMediaStudio: app / data / runtime roots.

Precedence, per root: environment > studio.local.json > legacy layout >
fresh-install default. Pure stdlib; resolve_paths() takes injectable
env/config/filesystem probes so the logic is unit-checkable without
touching a real install.

Roots
  app_root      the clone (contains freevideo-trial/, conversation-engine/)
  data_root     user data; holds media-workspaces/ and
                freevideo-trial/studio-data/ (clone-mirrored sub-layout)
  runtime_root  installed runtimes (electron/, ffmpeg/, node/, voice/, ...)
                default <app>/media-runtime, as in the legacy layout

Legacy layout (e.g. D:\\LEXI_App): data_root == app_root, workspaces at
<app>/media-workspaces, studio-data at <app>/freevideo-trial/studio-data
(the same <data>/freevideo-trial/studio-data formula as external data).
It is kept automatically when no env/config override is set AND
<app>/media-workspaces already exists. studio-data alone is NOT a legacy
marker: Electron creates freevideo-trial/studio-data/exports before the
backend first starts, so treating it as one would flip a fresh install
back to in-tree data. Pointing STUDIO_DATA_ROOT (or config data_root) at
the app root also selects the legacy sub-layout explicitly.

Fresh-install default data_root: <app>/data -- engine data under the
app (INSTALL_FIXLIST #11). The media library is separate: its root
defaults to the sibling <app-parent>/AiStudioMedia folder, media only.
The installer
writes studio.local.json beside the app (app root) pinning all three
roots, so defaults only matter for unconfigured runs. Nothing here
creates, moves or copies data; it only resolves paths.
"""
import json, os, re, shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CONFIG_NAME = 'studio.local.json'
ENV_TOKEN = '__STUDIO_TRIAL_ROOT__'  # replaced by render_env_ps1()
LEGACY_NODE = Path('D:/nodejs/node.exe')


@dataclass(frozen=True)
class StudioPaths:
    app_root: Path
    data_root: Path
    runtime_root: Path
    workspaces_root: Path
    studio_data_root: Path
    node_exe: Path | None = None      # explicit config/env value, if any
    config_path: Path | None = None   # studio.local.json actually read
    legacy_data: bool = False
    # Studio Library root (PR #22): its own key, deliberately NOT
    # derived from data_root — the library is the archive of record
    # and must not be re-pointed by a data-root repair. Default is the
    # sibling AiStudioMedia folder (Eli's two-folder layout: app +
    # media, 2026-12-21); library.db lives inside it.
    library_root: Path | None = None

    @property
    def resolved_library_root(self):
        return self.library_root or self.app_root.parent / 'AiStudioMedia'

    @property
    def trial_root(self): return self.app_root / 'freevideo-trial'
    @property
    def freevideo_home(self): return self.trial_root / 'runtime'
    @property
    def ffmpeg(self): return self.runtime_root / 'ffmpeg/ffmpeg.exe'
    @property
    def bundled_node(self): return self.runtime_root / 'node/node.exe'


def _expand(value, env):
    """Expand ~, %NAME% and $NAME/${NAME} from env (not os.environ)."""
    value = str(value).strip()
    home = env.get('USERPROFILE') or env.get('HOME')
    if home and (value == '~' or value.startswith(('~/', '~\\'))):
        value = home + value[1:]
    value = re.sub(r'%([A-Za-z_][A-Za-z0-9_]*)%',
                   lambda m: env.get(m.group(1), m.group(0)), value)
    value = re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)',
                   lambda m: env.get(m.group(1) or m.group(2), m.group(0)), value)
    return value


def _clean(value, env, base):
    """Expand and absolutize value; relative paths resolve against base."""
    path = Path(_expand(value, env))
    if not path.is_absolute():
        path = Path(base) / path
    return Path(os.path.normpath(path))


def _pick(env, env_name, config, config_key):
    """Return (value, from_config) honoring env > config; '' means unset."""
    if env.get(env_name, '').strip():
        return env[env_name], False
    value = config.get(config_key)
    if isinstance(value, str) and value.strip():
        return value, True
    return None, False


def _find_config(env, app_hint):
    """Locate studio.local.json; explicit STUDIO_CONFIG_FILE must exist."""
    explicit = env.get('STUDIO_CONFIG_FILE', '').strip()
    if explicit:
        path = _clean(explicit, env, Path.cwd())
        if not path.is_file():
            raise ValueError(f'STUDIO_CONFIG_FILE does not exist: {path}')
        return path
    candidates = []
    if env.get('STUDIO_APP_ROOT', '').strip():
        candidates.append(_clean(env['STUDIO_APP_ROOT'], env, Path.cwd()) / CONFIG_NAME)
    candidates += [app_hint / CONFIG_NAME, app_hint / 'freevideo-trial' / CONFIG_NAME]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_config(path):
    if path is None:
        return {}
    try:
        # utf-8-sig accepts plain UTF-8 AND a BOM: Windows PowerShell's
        # Set-Content -Encoding UTF8 writes a BOM by default, so a config
        # hand-edited in PowerShell must not brick startup with
        # "Unexpected UTF-8 BOM". The installer itself writes BOM-less
        # UTF-8 ([IO.File]::WriteAllText with UTF8Encoding($false)).
        config = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        # Fail loud: silently falling back to defaults could point Studio
        # at an empty data root and look like lost projects.
        raise ValueError(f'Cannot read {path}: {exc}') from exc
    if not isinstance(config, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return config


def _normalize(config):
    """Accept snake_case keys and the installer's camelCase schema.

    Install-Studio.ps1 writes {dataRoot, legacyLayout, paths:{workspaces,
    mediaRuntime, studioData, node, ...}}; snake_case keys win if both
    are present. paths.node is deliberately not mapped to node_exe: it is
    the expected bundled location, and treating it as explicit would
    block the PATH fallback when runtimes were skipped.
    """
    out = dict(config)
    for snake, camel in [('app_root', 'appRoot'), ('data_root', 'dataRoot'),
                         ('runtime_root', 'runtimeRoot'),
                         ('workspaces_root', 'workspacesRoot'),
                         ('studio_data_root', 'studioDataRoot'),
                         ('library_root', 'libraryRoot'),
                         ('node_exe', 'nodeExe')]:
        if snake not in out and isinstance(config.get(camel), str):
            out[snake] = config[camel]
    sub = config.get('paths')
    if isinstance(sub, dict):
        for snake, key in [('workspaces_root', 'workspaces'),
                           ('studio_data_root', 'studioData'),
                           ('library_root', 'library'),
                           ('runtime_root', 'mediaRuntime')]:
            if snake not in out and isinstance(sub.get(key), str):
                out[snake] = sub[key]
    return out


def resolve_paths(env=None, *, app_hint=None, config=None, config_path=None,
                  is_dir=None, windows=None):
    """Resolve all roots. env/config/probes injectable for unit checks.

    config: dict to use instead of reading studio.local.json (config_path
    then only supplies the base for relative values). is_dir: legacy
    probe, default Path.is_dir. windows: default os.name == 'nt'.
    """
    env = dict(os.environ if env is None else env)
    hint = Path(app_hint) if app_hint else Path(__file__).resolve().parent.parent
    if config is None:
        config_path = _find_config(env, hint)
        config = _load_config(config_path)
    config = _normalize(config)
    config_base = Path(config_path).parent if config_path else hint

    def resolve(env_name, key, base):
        value, from_config = _pick(env, env_name, config, key)
        return _clean(value, env, config_base if from_config else base) if value else None

    app_root = resolve('STUDIO_APP_ROOT', 'app_root', Path.cwd()) or Path(os.path.normpath(hint))

    data_root = resolve('STUDIO_DATA_ROOT', 'data_root', app_root)
    legacy = False
    if data_root is None:
        probe = is_dir or Path.is_dir
        if probe(app_root / 'media-workspaces'):
            data_root, legacy = app_root, True
        else:
            # Engine data under the app itself (<clone>\data). The
            # media library is NOT here: it lives in the sibling
            # AiStudioMedia folder (see library root below), so a
            # library rescan walks media only.
            data_root = app_root / 'data'
    elif os.path.normcase(str(data_root)) == os.path.normcase(str(app_root)):
        legacy = True  # explicitly pointed at the app: legacy sub-layout
    if config.get('legacyLayout') is True:
        legacy = True

    runtime_root = resolve('STUDIO_RUNTIME_ROOT', 'runtime_root', app_root) \
        or app_root / 'media-runtime'
    workspaces = resolve('STUDIO_WORKSPACES_ROOT', 'workspaces_root', app_root) \
        or data_root / 'media-workspaces'
    studio_data = resolve('STUDIO_STUDIO_DATA_ROOT', 'studio_data_root', app_root) \
        or data_root / 'freevideo-trial/studio-data'
    node = resolve('STUDIO_NODE_EXE', 'node_exe', app_root)
    # Library root: env > config > sibling AiStudioMedia default. A
    # configured value is respected exactly (it is the archive); only
    # the unset case falls back to the two-folder-layout default.
    library = resolve('STUDIO_LIBRARY_ROOT', 'library_root', app_root) \
        or app_root.parent / 'AiStudioMedia'
    return StudioPaths(app_root, data_root, runtime_root, workspaces,
                       studio_data, node, config_path, legacy, library)


@lru_cache(maxsize=1)
def paths():
    """Cached resolve_paths() for app code; config edits need a restart."""
    return resolve_paths()


def resolve_node_exe(env=None, *, resolved=None, app_hint=None, which=None,
                     is_file=None, legacy=LEGACY_NODE):
    """Node for the chat worker: env/config > bundled > PATH > legacy.

    An explicit STUDIO_NODE_EXE/config node_exe that does not exist is an
    error, not a silent fallback, so a typo cannot mask itself.
    """
    env = dict(os.environ if env is None else env)
    resolved = resolved or resolve_paths(env, app_hint=app_hint)
    is_file = is_file or Path.is_file
    if resolved.node_exe is not None:
        if is_file(resolved.node_exe):
            return resolved.node_exe
        raise FileNotFoundError(
            f'Node.js not found at configured STUDIO_NODE_EXE/node_exe: '
            f'{resolved.node_exe}. Fix the path or unset it.')
    if is_file(resolved.bundled_node):
        return resolved.bundled_node
    which = which or shutil.which
    found = which('node') or which('node.exe')
    if found:
        return Path(found)
    if legacy is not None and is_file(Path(legacy)):
        return Path(legacy)
    raise FileNotFoundError(
        'Node.js not found for the Studio chat worker. Tried, in order: '
        f'STUDIO_NODE_EXE/config node_exe (unset), {resolved.bundled_node}, '
        f'node on PATH, legacy {legacy}. Install Node into '
        f'{resolved.runtime_root / "node"}, put node on PATH, or set '
        'STUDIO_NODE_EXE to a node.exe.')


# --- Installer helpers ---------------------------------------------------
# env.ps1 is a template: literal single-quoted assignments (Electron's
# main.cjs regex-parses exactly that shape, so $PSScriptRoot expansion in
# the values would be invisible to it). The installer renders the token
# to the real freevideo-trial path; the trailing block only self-heals
# the token when the un-rendered template is dot-sourced by PowerShell
# (Start-Studio.ps1 path) and is a no-op in a generated file.
ENV_TEMPLATE = '''\
# Generated by the AiMediaStudio installer (studio_config.write_env_ps1).
# Literal single-quoted values on purpose: studio-app/main.cjs regex-reads
# $env:NAME = 'value' lines to build the backend environment. Do not
# replace them with $PSScriptRoot expressions or unquoted references;
# re-run the installer/render step after moving the app instead.
$env:FREEVIDEO_HOME = '__STUDIO_TRIAL_ROOT__\\runtime'
$env:FREEVIDEO_BOOTSTRAP_ROOT = '__STUDIO_TRIAL_ROOT__\\bootstrap'
$env:FREEVIDEO_AGENT = '0'
$env:PYTHONPATH = '__STUDIO_TRIAL_ROOT__\\FreeVideo'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:UV_SYSTEM_CERTS = 'true'
$env:UV_CACHE_DIR = '__STUDIO_TRIAL_ROOT__\\cache\\uv'
$env:UV_PYTHON_INSTALL_DIR = '__STUDIO_TRIAL_ROOT__\\python'
$env:UV_PYTHON_BIN_DIR = '__STUDIO_TRIAL_ROOT__\\python-bin'
$env:PIP_CACHE_DIR = '__STUDIO_TRIAL_ROOT__\\cache\\pip'
$env:HF_HOME = '__STUDIO_TRIAL_ROOT__\\cache\\huggingface'
$env:HF_HUB_CACHE = '__STUDIO_TRIAL_ROOT__\\cache\\huggingface\\hub'
$env:TORCH_HOME = '__STUDIO_TRIAL_ROOT__\\cache\\torch'
$env:XDG_CACHE_HOME = '__STUDIO_TRIAL_ROOT__\\cache'
$env:TEMP = '__STUDIO_TRIAL_ROOT__\\tmp'
$env:TMP = '__STUDIO_TRIAL_ROOT__\\tmp'
$env:GRADIO_TEMP_DIR = '__STUDIO_TRIAL_ROOT__\\tmp\\gradio'
$env:PYTHONPYCACHEPREFIX = '__STUDIO_TRIAL_ROOT__\\cache\\pycache'
$env:TRITON_CACHE_DIR = '__STUDIO_TRIAL_ROOT__\\cache\\triton'
$env:TORCHINDUCTOR_CACHE_DIR = '__STUDIO_TRIAL_ROOT__\\cache\\inductor'
$env:CUDA_CACHE_PATH = '__STUDIO_TRIAL_ROOT__\\cache\\cuda'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:DO_NOT_TRACK = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:YOLO_CONFIG_DIR = '__STUDIO_TRIAL_ROOT__\\config\\ultralytics'
$env:MPLCONFIGDIR = '__STUDIO_TRIAL_ROOT__\\cache\\matplotlib'
$env:OPENBLAS_NUM_THREADS = '8'
$env:SSL_CERT_FILE = '__STUDIO_TRIAL_ROOT__\\windows-trusted-roots.pem'
$env:REQUESTS_CA_BUNDLE = '__STUDIO_TRIAL_ROOT__\\windows-trusted-roots.pem'
# Un-rendered template dot-sourced by PowerShell: expand the token
# relative to this file. No-op once the installer has rendered literals.
if ($env:FREEVIDEO_HOME -like '*__STUDIO_TRIAL_ROOT__*') {
  @(Get-ChildItem Env: | Where-Object { $_.Value -like '*__STUDIO_TRIAL_ROOT__*' }) |
    ForEach-Object { Set-Item -Path ("Env:" + $_.Name) -Value $_.Value.Replace('__STUDIO_TRIAL_ROOT__', $PSScriptRoot) }
}
'''


def render_env_ps1(trial_root):
    """Render env.ps1 text for a freevideo-trial directory (pure)."""
    root = str(trial_root).rstrip('\\/')
    if not root or any(c in root for c in '\r\n'):
        raise ValueError(f'Invalid trial root for env.ps1: {trial_root!r}')
    # PowerShell single-quoted strings escape a quote by doubling it.
    # (main.cjs's [^']* regex still truncates at such a quote, so install
    # paths containing an apostrophe remain unsupported on that path.)
    return ENV_TEMPLATE.replace(ENV_TOKEN, root.replace("'", "''"))


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)
    return path


def write_env_ps1(trial_root):
    """Write the generated env.ps1 into freevideo-trial/; returns path."""
    trial_root = Path(trial_root)
    return _atomic_write(trial_root / 'env.ps1', render_env_ps1(trial_root))


def write_local_config(app_root, data_root, runtime_root, node_exe=None,
                       library_root=None):
    """Write studio.local.json beside the app (installer step)."""
    config = {'app_root': str(app_root), 'data_root': str(data_root),
              'runtime_root': str(runtime_root)}
    if node_exe:
        config['node_exe'] = str(node_exe)
    if library_root:
        config['library_root'] = str(library_root)
    return _atomic_write(Path(app_root) / CONFIG_NAME,
                         json.dumps(config, indent=2) + '\n')
