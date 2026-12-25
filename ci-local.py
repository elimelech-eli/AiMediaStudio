#!/usr/bin/env python3
"""ci-local: run the EXACT CI command in CI's posture, locally (PR #79).

Usage:  python3 ci-local.py [--keep] [--commit <ref>]

Why this exists (audit 4.2 / finding 3.7): three times (PRs #71, #76,
#78) a suite passed on the build machine and failed in GitHub's
runner, and the failing suite could only be NAMED by Eli downloading
the Actions log zip by hand. The disease is posture, not code: CI
runs on a bare windows-latest interpreter in a FRESH checkout, where
heavy optional dependencies (torch, diffusers, transformers, ...)
simply do not exist. Suites are written for that posture (guarded
PIL stubs, dependency-blocked green runs), but nothing local proved
it before push. This script is that proof:

  1. The tree under test is `git archive <ref>` (default HEAD)
     extracted to a temp dir -- the committed tree, never the
     working copy, exactly as actions/checkout sees it.
  2. The command is the workflow's own (.github/workflows/
     frontend-tests.yml): `node --test` over every file in
     freevideo-trial/ whose name matches test.*.(js|cjs), run from
     the tree root, with CI=true in the environment. The workflow's
     PowerShell -match is UNANCHORED, so names like
     studio-downloads.test.cjs match (the pattern matches their
     ".test.cjs" tail); discovery here mirrors it exactly -- files
     only (Get-ChildItem -File), unanchored AND case-insensitive
     (-match is case-insensitive; a case-sensitive or
     directory-admitting discovery silently tests a different
     set than CI does).
  3. The Python the Node shims find on PATH is a bare venv (no
     system site-packages) created for the run, exposed under the
     python/python3/py names the shims probe. Heavy optional deps
     (torch/torchaudio, diffusers, transformers, tokenizers, cv2,
     insightface, onnxruntime, psutil, accelerate, safetensors,
     gguf) are GENUINELY ABSENT there -- find_spec returns None and
     import raises ModuleNotFoundError, exactly the runner's
     posture. (An import-blocker hook was tried first and rejected:
     a find_spec that raises is NOT what absence looks like, and
     suites that guard on find_spec -- the audit suites do -- read
     it as a broken interpreter, not a bare one.) The one package
     pre-provisioned into the venv is the pinned Pillow
     (pillow==12.3.0): that is the state CI suites actually execute
     in after their shims' own provisioning step, reached in one
     install here instead of one per shim.
  4. The combined run's exit code is CI's verdict, locally. When
     it is red, each test file is re-run individually in the same
     posture to NAME the failing suites (the thing the log-zip
     ferry used to do by hand); when it is green, every discovered
     file is reported as passing on the combined run.

Platform note: the workflow targets windows-latest, and this
mirror runs on Windows too: the posture wrappers are
platform-native -- sh scripts on POSIX, .cmd batch wrappers on
Windows (CreateProcess cannot execute an extensionless sh script;
it fails with WinError 193, and PATHEXT resolves python.cmd on
PATH). The posture being mirrored -- fresh tree, bare
interpreter, exact command -- is the part that kept biting.
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HEAVY = ('torch', 'torchaudio', 'diffusers', 'transformers',
         'tokenizers', 'cv2', 'insightface', 'onnxruntime', 'psutil',
         'accelerate', 'safetensors', 'gguf')
PILLOW = 'pillow==12.3.0'

WRAPPER = '''\
#!/bin/sh
# ci-local interpreter wrapper: every probed name (python, python3,
# py) resolves to the posture venv's interpreter.
exec "%s" "$@"
'''

CMD_WRAPPER = '@echo off\r\n"%s" %%*\r\n'


def wrapper_filename(name, platform=None):
    """The on-disk wrapper name for a probed interpreter name.
    Windows wrappers carry .cmd: CreateProcess cannot execute an
    extensionless script (WinError 193), and PATHEXT is what makes
    'python' resolve to python.cmd on PATH."""
    return name + '.cmd' if (platform or os.name) == 'nt' else name


def wrapper_text(python, platform=None):
    """The wrapper body for the platform: an sh script on POSIX, a
    batch script on Windows -- each in the form that platform's
    process creation can actually execute."""
    if (platform or os.name) == 'nt':
        return CMD_WRAPPER % (python,)
    return WRAPPER % (python,)


def archive_tree(repo, ref, dest):
    raw = subprocess.run(['git', '-C', str(repo), 'archive', ref],
                         capture_output=True)
    if raw.returncode != 0:
        raise SystemExit('git archive %s failed: %s'
                         % (ref, raw.stderr.decode('utf-8', 'replace')))
    with tarfile.open(fileobj=io.BytesIO(raw.stdout)) as tar:
        tar.extractall(dest)


def build_posture(base, real_python, provision_pillow=True):
    """A bare venv (no system site-packages) whose interpreter is
    exposed as python/python3/py. Heavy deps are genuinely absent;
    the pinned Pillow is pre-provisioned (the state CI suites run
    in after their shims provision it). Returns the wrapper bin
    dir to prepend to PATH."""
    venv = base / 'venv'
    made = subprocess.run([real_python, '-m', 'venv', str(venv)],
                          capture_output=True, text=True)
    if made.returncode != 0:
        raise SystemExit('ci-local: venv creation failed: %s'
                         % (made.stderr or made.stdout))
    python = venv / ('Scripts/python.exe' if os.name == 'nt'
                     else 'bin/python')
    if provision_pillow:
        pip = None
        for _attempt in range(2):
            pip = subprocess.run(
                [str(python), '-m', 'pip', 'install', '--quiet', PILLOW],
                capture_output=True, text=True)
            if pip.returncode == 0:
                break
        if pip is None or pip.returncode != 0:
            raise SystemExit('ci-local: provisioning %s failed: %s'
                             % (PILLOW, (pip.stderr or pip.stdout)
                                if pip else 'no attempt ran'))
    bindir = base / 'bin'
    bindir.mkdir()
    for name in ('python', 'python3', 'py'):
        wrapper = bindir / wrapper_filename(name)
        # write_bytes: the .cmd body carries CRLF, which text mode
        # would double-translate on Windows.
        wrapper.write_bytes(wrapper_text(python).encode('utf-8'))
        if os.name != 'nt':
            wrapper.chmod(0o755)
    return bindir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', default='HEAD',
                        help='git ref to test (default: HEAD)')
    parser.add_argument('--keep', action='store_true',
                        help='keep the temp tree for inspection')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    node = shutil.which('node')
    if not node:
        raise SystemExit('node not found on PATH; CI cannot run either')
    real_python = shutil.which('python3') or shutil.which('python')
    if not real_python:
        raise SystemExit('no Python interpreter found on PATH')
    real_python = str(Path(real_python).resolve())
    base = Path(tempfile.mkdtemp(prefix='ci-local-'))
    try:
        fresh = base / 'tree'
        fresh.mkdir()
        archive_tree(repo, args.commit, fresh)
        bindir = build_posture(base, real_python)
        trial = fresh / 'freevideo-trial'
        tests = sorted(p.name for p in trial.iterdir()
                       if p.is_file()
                       and re.search(r'test.*\.(js|cjs)$', p.name,
                                     re.IGNORECASE))
        if not tests:
            raise SystemExit('no test files matched the CI glob')
        command = [node, '--test'] + ['freevideo-trial/' + n
                                      for n in tests]
        env = dict(os.environ)
        env['PATH'] = str(bindir) + os.pathsep + env.get('PATH', '')
        env['CI'] = 'true'
        env.pop('PYTHONPATH', None)
        print('ci-local: %s at %s -- %d test files, posture: '
              'fresh archive tree + bare venv (absent: %s)'
              % (args.commit,
                 subprocess.run(['git', '-C', str(repo), 'rev-parse',
                                 '--short', args.commit],
                                capture_output=True, text=True)
                 .stdout.strip(),
                 len(tests), '/'.join(HEAVY)))
        print('ci-local: ' + ' '.join(command[:2]) + ' ...')
        run = subprocess.run(command, cwd=fresh, env=env,
                             capture_output=True, text=True)
        sys.stdout.write(run.stdout)
        if run.stderr:
            sys.stderr.write(run.stderr)
        # Failure evidence in either reporter dialect: TAP's
        # "not ok N - name" or the spec reporter's failure marks
        # and summary count.
        failed_names = []
        spec_failures = 0
        for line in run.stdout.splitlines():
            stripped = line.strip()
            tap = re.match(r'not ok \d+ - (.+)$', stripped)
            if tap:
                failed_names.append(tap.group(1))
            elif stripped.startswith('✖'):
                failed_names.append(stripped[1:].strip())
            summary = re.match(r'ℹ fail (\d+)$', stripped)
            if summary:
                spec_failures = int(summary.group(1))
        if run.returncode == 0 and not failed_names \
                and not spec_failures:
            print('ci-local: per-suite verdicts (combined run):')
            for name in tests:
                print('  PASS %s' % name)
            print('ci-local: GREEN -- locally green now means CI green')
            return 0
        print('ci-local: combined run RED (exit %d); naming the '
              'failing suites file by file...' % run.returncode)
        for name in failed_names:
            print('  failing test: %s' % name)
        failed_files = []
        for name in tests:
            single = subprocess.run(
                [node, '--test', 'freevideo-trial/' + name],
                cwd=fresh, env=env, capture_output=True, text=True)
            verdict = 'PASS' if single.returncode == 0 else 'FAIL'
            if single.returncode != 0:
                failed_files.append(name)
            print('  %s %s' % (verdict, name))
        print('ci-local: RED -- %s'
              % (', '.join(failed_files) if failed_files
                 else 'node --test exited %d' % run.returncode))
        return 1
    finally:
        if args.keep:
            print('ci-local: tree kept at %s' % base)
        else:
            shutil.rmtree(base, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
