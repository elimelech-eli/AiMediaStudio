# Installing AiMediaStudio from a fresh clone

Windows x64 only. You need an NVIDIA GPU (~8 GB VRAM minimum, 16 GB RAM) for
video/image generation, a current NVIDIA driver, and a lot of disk (below).
Model weights are never in git; the installer downloads them from their
official sources and verifies SHA256 hashes before use.

## Fresh install (3 commands)

```powershell
git clone <repo-url> AiMediaStudio
cd AiMediaStudio
.\Install-Studio.cmd
```

That's it. The installer is idempotent and resumable: if it is interrupted or
a download fails, fix the cause and run the same command again — completed
work is reused and nothing is ever deleted. Preview everything first with
`.\Install-Studio.ps1 -WhatIf`.

Useful switches:

| Switch | Effect |
|---|---|
| `-DataRoot E:\AiMediaStudio-data` | Put data/runtimes somewhere other than the default beside the clone |
| `-LegacyLayout` | Reuse the existing `D:\LEXI_App` install's data/runtimes in place (see Migration) |
| `-InstallPrereqs` | Install missing Git/Python 3.12/Node via winget (otherwise they're only reported, with the exact winget commands printed) |
| `-AcceptModelLicenses` | Pass `--yes --accept-model-license` to FreeVideo setup instead of its interactive license review |
| `-LinkLegacyNode` | Create a `D:\nodejs` junction to the provisioned local Node if `D:\nodejs` is absent (only needed by older checkouts that hardcode that path) |
| `-SkipEngine` / `-SkipImageModel` / `-SkipRuntimes` / `-SkipHermes` / `-SkipPdf` | Skip a component (e.g. to test the layout quickly) |
| `-NoShortcut` | Don't create the desktop shortcut |

Start Studio afterwards from the **FreeVideo Studio** desktop shortcut (or
`Start-FreeVideo-Studio.cmd`); it serves http://127.0.0.1:57846. Browser
fallback: `freevideo-trial\Start-Studio.ps1`.

## What the installer does

1. Reports Git / Python 3.12 / Node / GPU versions (installs system software
   only with `-InstallPrereqs`).
2. Checks disk space against the budget below and fails before changing
   anything if there isn't enough.
3. Creates the data root and directory junctions from the clone into it
   (`media-workspaces`, `media-runtime`, `freevideo-trial\runtime`,
   `freevideo-trial\studio-data`, `conversation-engine\models`,
   `conversation-engine\runtime`) — only where the in-tree path is absent.
   An existing real directory is used in place; nothing is moved or deleted.
4. Writes `studio.local.json` (recorded layout) and regenerates
   `freevideo-trial\env.ps1` for the actual paths (previous versions backed
   up alongside as `.bak-<timestamp>`).
5. Runs FreeVideo's own setup (`freevideo.ps1 setup --environment unified`)
   for the Python 3.12 env, torch/CUDA and the prepared video model pack,
   then the image-pack CLI for the Qwen Image 2.1 Turbo pack (16.1 GiB).
6. Downloads pinned, SHA256-verified local runtimes: Electron 45.8.2,
   FFmpeg 9.1 essentials (gyan.dev), Node 24.21.0 LTS, llama.cpp b11669
   (CPU + CUDA + cudart, hashes from `conversation-engine/installation.json`),
   and the Hermes 3 8B Q4_K_M default writing model. Installs the pinned
   PDF/OCR packages from `freevideo-trial\requirements-pdf.txt`, and
   provisions the voice runtime (pinned CPython 3.11 + pinned
   `freevideo-trial\requirements-voice.txt`).
7. Creates the desktop shortcut and prints next steps. Optional catalog
   models (other writing/vision/voice/SFX variants) download in-app from
   **Settings → Models** once Studio runs.

**Voice is provisioned too (PR #26):** the installer downloads a pinned,
SHA256-verified CPython 3.11 (python-build-standalone) into
`media-runtime\python311`, creates `media-runtime\voice\.venv` from it and
installs the pinned `freevideo-trial\requirements-voice.txt`. A failure
degrades voice only (named in the install summary with its remedy); the two
voice models (voice-base-06, voice-design-17) still download in-app from
**Settings \u2192 Models**. Skip it with `-SkipVoice`.

## Prerequisites

- Windows 10/11 x64, PowerShell 5.1+ (built in), `curl.exe` (built in).
- NVIDIA GPU + driver (`nvidia-smi` on PATH) for generation.
- Git (for clone/update): `winget install -e --id Git.Git`
- Optional: Python 3.12 (`winget install -e --id Python.Python.3.12`) —
  FreeVideo setup bootstraps its own pinned Python if absent.
- Optional: system Node (`winget install -e --id OpenJS.NodeJS.LTS`) — a
  pinned local copy is provisioned regardless; see the `D:\nodejs` note in
  Troubleshooting.

## Disk budget (fresh install, approximate)

| Component | Size |
|---|---|
| FreeVideo engine env (torch/CUDA etc.) + prepared video pack | ~35 GB |
| Image model pack (Qwen Image 2.1 Turbo) | 16.1 GiB |
| Hermes 3 8B Q4_K_M | 4.9 GB |
| Electron + FFmpeg + Node + llama.cpp | ~1 GB |
| Caches, temp, download staging headroom | ~15 GB |
| **Total to have free** | **~75 GB** |

Extra, only if you download them in-app: voice packs (GBs), AudioLDM2
4.5 GB, Cydonia Heretic 24B 14.3 GB, other writing/vision models, plus your
own projects/generated media. The installer estimates the *additional* need
based on what's already present and refuses to start if the data drive
can't cover it.

## Where data lives

- **Clone** (git): source code, `studio.local.json`, generated `env.ps1`,
  junctions into the data root.
- **Data root** (default `<clone>\data` — engine data under the app; the media library is separate, in the sibling `AiStudioMedia` folder):
  `media-workspaces\` (projects, Free work, assets, conversations, shared
  voices, model registry/downloads), `media-runtime\` (Electron, FFmpeg,
  Node, voice, PDF packages), `freevideo-trial\runtime\` (engine env +
  video/image model packs), `conversation-engine\` (llama.cpp + Hermes),
  `downloads\` (verified archives, resumable partials).

**Backup note:** git is not a backup of your data. Back up the data root —
at minimum `media-workspaces\` (projects/voices/media) — with your usual
backup tool. Model packs and runtimes can be re-downloaded by re-running
the installer; projects and saved voices cannot.

## Migration from `D:\LEXI_App`

No move required. Clone anywhere and point the installer at the existing
install:

```powershell
git clone <repo-url> AiMediaStudio
cd AiMediaStudio
.\Install-Studio.ps1 -LegacyLayout
```

`-LegacyLayout` sets the data root to `D:\LEXI_App`; junctions in the new
clone point at the existing `media-workspaces`, `media-runtime`, runtime and
model folders, so projects, voices, runtimes and packs are reused in place.
The old tree keeps working as before. (If you run the installer inside
`D:\LEXI_App` itself, it's detected as in-place and no junctions are made.)

Optional move later: stop Studio, copy the data folders to the new location
(e.g. `robocopy D:\LEXI_App\media-workspaces E:\AiMediaStudio-data\media-workspaces /E`),
delete only the *junctions* in the clone (not their targets), then re-run
`.\Install-Studio.ps1 -DataRoot E:\AiMediaStudio-data`. Verify Studio opens
your projects before deleting anything from the old location — and note
`media-workspaces\models\registry.json` and
`freevideo-trial\runtime\machine.json` contain absolute paths that may need
re-verification in Settings → Models after a move.

## Updating

```powershell
.\Update-Studio.ps1
```

Refuses to run with a dirty working tree (installer-generated
`studio.local.json` / `env.ps1` are excluded), pulls fast-forward only
(never force/merge/reset), then re-runs the installer idempotently.
Restart Studio afterwards: closing the Electron window does not stop the
backend — stop the old `python.exe` running `studio.py` first, then start
from the shortcut and hard-refresh the browser UI if you use it.

## Troubleshooting

- **Execution policy blocks the script:** use `Install-Studio.cmd`, or
  `powershell -ExecutionPolicy Bypass -File .\Install-Studio.ps1`.
- **Download interrupted / hash mismatch:** re-run the installer; partials
  resume and verified files are skipped. A hash mismatch keeps the file
  unextracted (`.partial` / `.mismatch-<timestamp>`) and fails loud — do
  not use it; check your network/proxy and re-run.
- **Writing/chat worker fails, Node missing:** updated `studio_chat.py`
  resolves Node via `studio_config.py` (config → `media-runtime\node` →
  PATH → legacy `D:\nodejs`). On an older checkout that still hardcodes
  `D:\nodejs\node.exe`, re-run with `-LinkLegacyNode` or install Node
  system-wide.
- **Electron window opens but Studio never loads:** check
  `freevideo-trial\logs\studio.err.log`; usually the engine env is missing
  (re-run installer without `-SkipEngine`) or an old backend is still
  running on port 57846.
- **Voice unavailable:** expected on a fresh install until the manual voice
  step above is done.
- **PDF attachments fail:** re-run the installer (PDF packages step); check
  `media-runtime\pdf-python\rapidocr_onnxruntime` exists.
- **"Junction to somewhere else" warning:** a previous layout exists. The
  installer leaves it untouched and uses the existing target; remove the
  junction yourself (delete the link only, not its contents) and re-run if
  you want it repointed.

## Honest unverified list

This installer was written and syntax-reviewed on Linux; it has **not** been
run on a Windows machine yet. Specifically unverified:

- End-to-end fresh-clone run (engine setup duration/prompts, image pack CLI
  invocation, junction behavior with Studio's path-containment checks).
- Electron 45.8.2 as a replacement for the previously installed (unrecorded)
  Electron version; its pinned SHA256 is cross-checked against Electron's
  official `SHASUMS256.txt` at install time and the installer refuses to
  proceed on mismatch.
- FFmpeg 9.1 essentials build behavior with Studio's join/frame/probe calls.
- llama.cpp b11669 asset names/digests via the GitHub API (hash-gated;
  manual fallback printed on mismatch).
- PDF/OCR packages installed via `pip --target` (OCR weights assumed inside
  the rapidocr package; the old `pdf-runtime.json` hashes are not in repo).
- Voice runtime provisioning (manual step only, see above).
- Path relocation is partial: `studio_config.py` resolves the main roots
  from `studio.local.json`, but voice/PDF/conversation/Electron paths still
  derive from the clone tree and rely on the installer's junctions. A
  config-only relocation without junctions would split those.
