"""Persistent ImageRunner owner; stdin/stdout contain one JSON object per line."""
import argparse
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time


class Inbox:
    """Read cancellation while the main thread is inside a denoising step."""
    def __init__(self, stream, send):
        self.stream = stream
        self.send = send
        self.rows = queue.Queue()
        self.cancel = threading.Event()
        self.closed = threading.Event()
        self.mutex = threading.Lock()
        self.busy = False
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        try:
            while not self.closed.is_set():
                line = self.stream.readline(64 * 1024 + 1)
                if not line:
                    break
                try:
                    if len(line.encode('utf-8')) > 64 * 1024:
                        raise ValueError('invalid_request')
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError('invalid_request')
                    action = value.get('action')
                    with self.mutex:
                        if action == 'cancel':
                            if self.busy:
                                self.cancel.set()
                        elif action == 'close':
                            break
                        elif action in ('generate', 'refine'):
                            if self.busy:
                                self.send(phase='error', code='busy')
                            else:
                                self.busy = True
                                self.cancel.clear()
                                self.rows.put(value)
                        else:
                            raise ValueError('invalid_request')
                except (ValueError, UnicodeError):
                    self.send(phase='error', code='invalid_request')
        finally:
            self.closed.set()
            self.cancel.set()
            self.rows.put(None)


def _flatten(image):
    """RGB copy; transparency is shown on white, as the encoder's vision tower sees it."""
    from PIL import Image
    if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        base = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(base, rgba).convert('RGB')
    return image.convert('RGB')


def _refine_phase(pack_dir, value, stack, progress, cancel):
    """Second half of a refine job, in a worker that never held Qwen.

    The Qwen worker saved the base image and exited so the OS could
    reclaim its whole heap; this process starts clean, so the verified
    handoff gate (release_resident_memory) measures the machine as it
    actually is and still fails loud -- MemoryError, reported as
    no_memory -- when the memory genuinely is not there. The base file
    is consumed here on success and on failure alike; if this process
    dies before it can consume it, the Service sweeps the leftover.
    """
    from PIL import Image
    from .chroma_refine import refine as chroma_refine, release_resident_memory
    base_path = Path(value['base_path'])
    try:
        base = _flatten(stack.enter_context(Image.open(base_path)))
        release_resident_memory()
        refine = value['refine']
        image = chroma_refine(pack_dir, base, value['prompt'],
                              denoise=refine['denoise'], steps=refine['steps'],
                              cfg=refine['cfg'], seed=value.get('seed'),
                              progress=progress, cancel=cancel)
        if cancel():
            raise InterruptedError('cancelled')
        # The parent chooses a fresh path under ComfyUI input.
        # Exclusive creation never replaces an existing user file.
        with Path(value['path']).open('xb') as target:
            image.save(target, format='PNG')
    finally:
        try:
            base_path.unlink()
        except OSError:
            pass


def load_runner(pack_dir, device, *, progress=None, dit_mode=None):
    # Importing this module in ComfyUI or in CPU protocol tests never loads torch.
    from .image_runner import ImageRunner
    return ImageRunner(pack_dir, device=device, progress=progress, dit_mode=dit_mode)


def serve(pack_dir, *, device='cuda', idle_seconds=180., stream=None, output=None, factory=None):
    stream = sys.stdin if stream is None else stream
    output = sys.stdout if output is None else output
    factory = factory or load_runner
    output_mutex = threading.Lock()

    def send(**row):
        with output_mutex:
            output.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + '\n')
            output.flush()

    inbox = Inbox(stream, send)
    runner = None
    # The explicit per-job DiT mode the warm runner was built with
    # (PR #82): None when it was built by the global resolution.
    # A runner's DiT is fixed at construction, so a request whose
    # mode differs from the warm runner's never rides it -- the
    # runner is closed and rebuilt for the requested mode (see
    # _runner_for below).
    runner_explicit = None

    def build_runner(requested):
        # A default (mode-less) request builds exactly as before
        # this PR: the factory's own global resolution decides.
        if requested is None:
            return factory(pack_dir, device, progress=progress)
        return factory(pack_dir, device, progress=progress,
                       dit_mode=requested)

    def runner_for(requested):
        nonlocal runner, runner_explicit
        if runner is not None:
            built = getattr(runner, 'dit_mode', None)
            stale = False
            if requested is not None:
                # Explicit request: the warm runner serves it only
                # if it was built for this mode, or its global
                # build resolved to this very mode.
                stale = (runner_explicit != requested
                         and built != requested)
            elif runner_explicit is not None:
                # Default request after an explicit build: the warm
                # runner serves it only if its mode is still what
                # the global resolution would build now.
                from .dit_choice import dit_mode as global_dit_mode
                stale = built != global_dit_mode(pack_dir)
            if stale:
                with redirect_stdout(sys.stderr):
                    runner.close()
                runner = None
                runner_explicit = None
        if runner is None:
            runner = build_runner(requested)
            runner_explicit = requested
        return runner

    try:
        while not inbox.closed.is_set():
            try:
                value = inbox.rows.get(timeout=idle_seconds)
            except queue.Empty:
                break
            if value is None or inbox.closed.is_set():
                break
            started = time.monotonic()
            result = None
            try:
                from PIL import Image
                with ExitStack() as stack, redirect_stdout(sys.stderr):
                    if inbox.cancel.is_set():
                        raise InterruptedError('cancelled')
                    progress = lambda stage, fraction: send(phase='progress', stage=stage, fraction=fraction)
                    if value.get('action') == 'refine':
                        # Second half of a refine job, dispatched to a
                        # fresh worker: this process never held Qwen, so
                        # the handoff gate inside measures a machine the
                        # Qwen stage no longer occupies.
                        _refine_phase(pack_dir, value, stack, progress,
                                      inbox.cancel.is_set)
                        # The DiT mode of the generation half (PR
                        # #83): this worker runs no DiT of its own,
                        # so the row repeats the mode the stage-1
                        # runner EXECUTED -- the value's dit_mode
                        # exists only because the Service copied it
                        # from that runner's handoff row, never from
                        # the job's request. The record states the
                        # executed mode, sourced from the runner
                        # that ran, on the refine path too.
                        outcome = dict(phase='result', path=value['path'],
                                       plan=value.get('plan'),
                                       dit_mode=value.get('dit_mode'))
                    else:
                        runner = runner_for(value.get('dit'))
                        references = []
                        for path in value.get('images', []):
                            image = stack.enter_context(Image.open(path))
                            references.append(_flatten(image))
                        loras = []
                        for entry in value.get('loras', []):
                            path = Path(pack_dir) / entry['file']
                            if not path.is_file():
                                raise ValueError('LoRA not installed: ' + entry['id'])
                            loras.append((path, entry['strength']))
                        # A Studio-trained LoRA (PR #81) rides its own
                        # key from the Service: an absolute path the
                        # Studio's queue resolved and SHA-verified
                        # against the training catalog at dispatch.
                        # It is never resolved against the pack
                        # directory -- the pack catalog is not its
                        # home. A named file that is not on disk fails
                        # the job by name instead of surfacing as a
                        # bare loader error. It composes after the
                        # pack entries in the same generate() call,
                        # so the same LoRAAttachment wraps the whole
                        # generation -- reference images included.
                        trained = value.get('trained_lora')
                        if trained is not None:
                            trained_path = Path(trained['path']) if trained.get('path') else None
                            if trained_path is None or not trained_path.is_file():
                                raise ValueError('Trained LoRA not installed: ' + str(trained.get('id')))
                            loras.append((trained_path, trained['strength']))
                        # The LoRA stack rides its own key from
                        # the Service, same discipline per entry:
                        # absolute queue-verified paths, appended
                        # in the order the job named them, after
                        # the singular entry -- the composition
                        # order IS the list order, end to end.
                        for trained in value.get('trained_loras') or []:
                            trained_path = Path(trained['path']) if trained.get('path') else None
                            if trained_path is None or not trained_path.is_file():
                                raise ValueError('Trained LoRA not installed: ' + str(trained.get('id')))
                            loras.append((trained_path, trained['strength']))
                        image = runner.generate(
                            value['prompt'], width=value['width'], height=value['height'],
                            seed=value.get('seed'), reference_images=references, loras=loras,
                            progress=progress,
                            cancel=inbox.cancel.is_set,**({'checkpoint_directory':value['checkpoint_directory']} if value.get('checkpoint_directory') else {}))
                        # Read the plan before the refine handoff closes
                        # the runner; stats() on the closed runner raised
                        # and every refined job failed after generating.
                        plan = runner.stats().get('plan')
                        # The mode this runner actually loaded (PR
                        # #82), captured before the refine handoff
                        # closes it: the result row states the mode
                        # that ran, not the mode that was asked for.
                        used_mode = getattr(runner, 'dit_mode', None)
                        refine = value.get('refine')
                        if refine:
                            if inbox.cancel.is_set():
                                raise InterruptedError('cancelled')
                            # Free Qwen VRAM before Chroma loads (8GB card).
                            runner.close(); runner = None; runner_explicit = None
                            # Hand the refine to a FRESH worker process
                            # and exit: close() + gc verifiably freed the
                            # weights, but the process heap kept ~13 GiB
                            # committed, the handoff gate measured the
                            # shortfall, and two live refine jobs died
                            # with no_memory on an otherwise idle 32 GiB
                            # machine. Process exit is the only release
                            # the OS guarantees, so the base image
                            # crosses over as a file and the parent
                            # dispatches the 'refine' action to a new
                            # worker, whose gate runs in a process that
                            # never held Qwen.
                            base_path = value['path'] + '.base.png'
                            with Path(base_path).open('xb') as target:
                                image.save(target, format='PNG')
                            outcome = dict(phase='handoff', path=base_path, plan=plan,
                                           dit_mode=used_mode)
                            inbox.closed.set()
                        else:
                            if inbox.cancel.is_set():
                                raise InterruptedError('cancelled')
                            # The parent chooses a fresh path under ComfyUI input.
                            # Exclusive creation never replaces an existing user file.
                            with Path(value['path']).open('xb') as target:
                                image.save(target, format='PNG')
                            outcome = dict(phase='result', path=value['path'], plan=plan,
                                           dit_mode=used_mode)
                result = dict(outcome, seconds=time.monotonic() - started)
            except SystemExit as error:
                if error.code!=77:raise
                result=dict(phase='paused');inbox.closed.set()
            except MemoryError as error:
                result = dict(phase='error', code='no_memory',
                              error_type=type(error).__name__,
                              error_detail=str(error)[:1000],
                              message_zh='内存或显存不足，请降低图像尺寸或减少参考图。')
                # The executed DiT mode rides failure rows too
                # (PR #83): a runner was built for this job, so
                # its loaded mode is a fact about the execution,
                # and the record states it on failure exactly as
                # on success. No runner (the failure preceded any
                # build) = no mode, honestly absent.
                if runner is not None:
                    built_mode = getattr(runner, 'dit_mode', None)
                    if built_mode:
                        result['dit_mode'] = built_mode
            except Exception as error:
                # The code stays the only user-facing word, but the
                # exception's type and message ride along for the
                # Studio's local event log: a bare 'generation_failed'
                # once hid a gated-repo refusal that killed every
                # refine a second into stage 1, undiagnosable from the
                # log. The detail travels only over this local pipe to
                # the parent process on the same machine; it may echo
                # prompts, filenames or model paths, so it is never put
                # in the user-facing message.
                code = ('cancelled' if inbox.cancel.is_set() else
                        'no_memory' if type(error).__name__ == 'OutOfMemoryError' else 'generation_failed')
                result = dict(phase='error', code=code,
                              error_type=type(error).__name__,
                              error_detail=str(error)[:1000])
                # Executed DiT mode on failure rows (PR #83), as
                # on the MemoryError path above.
                if runner is not None:
                    built_mode = getattr(runner, 'dit_mode', None)
                    if built_mode:
                        result['dit_mode'] = built_mode
            finally:
                with inbox.mutex:
                    inbox.busy = False
                    if result is not None:
                        send(**result)
    finally:
        inbox.closed.set()
        inbox.cancel.set()
        if runner is not None:
            with redirect_stdout(sys.stderr):
                runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack_dir', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--idle-seconds', type=float, default=180.)
    args = parser.parse_args()
    if not 0 < args.idle_seconds < float('inf'):
        parser.error('--idle-seconds must be positive and finite')
    stream = None
    if os.name == 'nt':
        from ..win32 import private_stdin
        try:
            stream = private_stdin()
        except OSError as error:
            print('private stdin unavailable, reading stdin directly: %s' % error, file=sys.stderr, flush=True)
    serve(args.pack_dir, device=args.device, idle_seconds=args.idle_seconds, stream=stream)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
