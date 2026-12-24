"""Detached model download worker -- entry point (Downloads PR).

Run by the Studio backend (spawned detached from
studio_downloads.ensure_worker) or by hand / a Windows scheduled
task:

    python studio_download_worker.py --root <models root>

It drains download-queue.json in the models root (resumable,
verified, one model at a time) and writes download-worker-state.json
as it goes, then exits when the queue is empty. It never touches the
GPU and never imports the Studio backend. See studio_downloads.py
for the design and Eli's agent-free download law.
"""
import sys,urllib.request
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))

def main(argv):
 if '--root' not in argv:
  print('usage: studio_download_worker.py --root <models root>')
  return 2
 root=Path(argv[argv.index('--root')+1])
 import studio_downloads
 opener=None
 try:
  # Production downloads go through the Studio's redirect policy,
  # exactly like the pre-PR in-process path did.
  from studio_models import SafeRedirect
  opener=urllib.request.build_opener(SafeRedirect())
 except Exception:
  opener=None
 studio_downloads.run_worker(root,opener=opener)
 return 0

if __name__=='__main__':
 raise SystemExit(main(sys.argv[1:]))
