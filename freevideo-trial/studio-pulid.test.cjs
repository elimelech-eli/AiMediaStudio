'use strict';
// Run the PuLID + face-detailer suite (PR #91) with whichever
// Python can import the house package (the CI runner's bare
// venv may lack Pillow -- the suite's catalog/detailer tests
// need it -- so provision a throwaway venv with the pinned
// Pillow there, mirroring studio-model-swap.test.cjs; the
// suite itself fakes torch/diffusers/InsightFace and skips
// its real-stack constructions where the stack is absent).
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const HERE = __dirname;
const TRIAL = HERE;
const FREEVIDEO = path.join(HERE, 'FreeVideo');

function candidates() {
  const list = [];
  if (process.env.FREEVIDEO_PYTHON) list.push(process.env.FREEVIDEO_PYTHON);
  list.push('python3', 'python');
  return list;
}

function probe(python) {
  const r = spawnSync(python, ['-c',
    'import PIL, sys; sys.exit(0)'], { encoding: 'utf8' });
  return r.status === 0;
}

function provision() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pulid-venv-'));
  const venvPy = process.platform === 'win32'
    ? path.join(dir, 'Scripts', 'python.exe')
    : path.join(dir, 'bin', 'python');
  for (const base of candidates()) {
    const mk = spawnSync(base, ['-m', 'venv', dir],
                         { encoding: 'utf8' });
    if (mk.status !== 0 || !fs.existsSync(venvPy)) continue;
    const pip = spawnSync(venvPy, ['-m', 'pip', 'install', '-q',
      'pillow==12.3.0'], { encoding: 'utf8', timeout: 240000 });
    if (pip.status === 0 && probe(venvPy)) return venvPy;
  }
  return null;
}

function pickPython() {
  for (const c of candidates()) if (probe(c)) return c;
  return provision();
}

test('studio_pulid python suite', { timeout: 300000 }, (t) => {
  const python = pickPython();
  if (!python) {
    t.skip('no PIL-capable Python and venv provisioning failed');
    return;
  }
  const env = { ...process.env,
                PYTHONPATH: [TRIAL, FREEVIDEO].join(path.delimiter) };
  const r = spawnSync(python,
    ['-m', 'unittest', 'test_studio_pulid', '-v'],
    { cwd: TRIAL, env, encoding: 'utf8', timeout: 280000 });
  if (r.status !== 0) {
    throw new Error('test_studio_pulid failed:\n' +
      (r.stdout || '') + (r.stderr || ''));
  }
});
