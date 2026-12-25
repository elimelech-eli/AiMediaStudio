"""PR #73: the video resource planner's transient-RAM refusal.

Live defect (Wan job 9ad1e3e7, 2026-12-25): the first job ever to pass
the Wan import died at before-encoding planning with
"RAM: 1.92 GiB available, 2.00 GiB reserved for system growth,
-0.08 GiB usable; minimum 3.60 GiB. RAM shortfall: 3.68 GiB."
on a machine that showed 17.3 GiB free minutes later. The planner
samples availability once, immediately after the job's own model-load
staging (the queue's residency swap loads the pipeline before the
engine worker starts), so the sample caught the staging peak.

The fix is bounded re-measurement in automatic_profile: a RAM-only,
capacity-possible refusal with no resident idle-cache session to
release is re-sampled a few times over a short window before it
refuses. These tests drive the REAL automatic_profile + choose() with
scripted detect() sequences -- the exact live numbers are the
regression case -- and pin the guard's edges: persistent shortfalls
refuse with the same error, GPU refusals never re-measure, and the
demonstrated-RAM retention credit still cannot admit.
"""
import sys
import types
import unittest
from unittest import mock

# The bare CI interpreter has no psutil; generate's import chain pulls
# it transitively via resource_history, which the planner path never
# calls. Stand it in only when absent (PR #71 precedent).
try:
    import psutil  # noqa: F401
except ImportError:
    sys.modules['psutil'] = types.ModuleType('psutil')

from freevideo_engine import generate, policy
from freevideo_engine.hardware import Hardware
from freevideo_engine.geometry import geometry

GiB = 1 << 30
RAM_TOTAL = int(31.6 * GiB)
DIP = int(1.92 * GiB)        # the live job's availability reading
RECOVERED = int(17.3 * GiB)  # the same machine, minutes later
GPU_FREE = int(6.97 * GiB)   # the live job's GPU reading (passed)


def hardware(ram_available, vram_free=GPU_FREE):
    return Hardware(gpu_name='NVIDIA GeForce RTX 3060 Ti', capability=(8, 6),
                    vram_total=8 * GiB, vram_free=vram_free,
                    ram_total=RAM_TOTAL, ram_available=ram_available,
                    system='Windows')


class ScriptedDetect:
    """detect() returning the scripted availability sequence, then
    repeating the last reading (a settled machine)."""

    def __init__(self, readings):
        self.readings = list(readings)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.readings[min(self.calls - 1, len(self.readings) - 1)]


def plan(detect, **kwargs):
    """Run the real automatic_profile against a scripted machine."""
    args = types.SimpleNamespace(
        prompt_file='prompt.txt', vram_gib=None, ram_gib=None,
        attention='auto', gpu_reserve_gib=None, ram_reserve_gib=None,
        task=None, cache=None)
    canvas = geometry(832, 480, frames=121)
    canvas['steps'] = 30
    evidence = []
    with mock.patch.object(generate, 'RAM_REMEASURE_INTERVAL_SECONDS', 0), \
         mock.patch('freevideo_engine.hardware.detect', detect), \
         mock.patch('freevideo_engine.resident_process.credit',
                    lambda raw, environment=None, reuse_encoder=False: (raw, None)), \
         mock.patch('freevideo_engine.kernel_capabilities.available_backends',
                    lambda hw, probe_missing=False: {'cudnn', 'torch-flash'}), \
         mock.patch('freevideo_engine.adaptive.demonstrated_local_ram',
                    lambda *a: None), \
         mock.patch('freevideo_engine.system.system_memory',
                    lambda: {'total_bytes': RAM_TOTAL, 'available_bytes': DIP}):
        result = generate.automatic_profile(
            args, canvas, stage=kwargs.get('stage', 'before-encoding'),
            evidence=evidence, environment={})
    return result, evidence


class RamRemeasurementTests(unittest.TestCase):

    def test_transient_dip_then_recover_is_admitted(self):
        detect = ScriptedDetect([hardware(DIP), hardware(RECOVERED)])
        (_, _, profile), evidence = plan(detect)
        self.assertIn('engine', profile)
        row = evidence[-1]
        self.assertEqual(row['status'], 'admitted')
        remeasurement = row['ram_remeasurement']
        self.assertTrue(remeasurement['admitted'])
        self.assertEqual(len(remeasurement['samples']), 1)
        self.assertEqual(remeasurement['samples'][0]['ram_available_bytes'], RECOVERED)
        self.assertTrue(remeasurement['samples'][0]['admitted'])
        # One initial sample + exactly one re-measurement.
        self.assertEqual(detect.calls, 2)

    def test_persistent_shortfall_refuses_with_the_live_error(self):
        detect = ScriptedDetect([hardware(DIP)])
        with self.assertRaises(policy.ResourceBudgetError) as caught:
            plan(detect)
        text = str(caught.exception)
        # The failing job's exact numbers, replayed as the regression.
        self.assertIn('RAM: 1.92 GiB available, 2.00 GiB reserved for system growth, '
                      '-0.08 GiB usable; minimum 3.60 GiB.', text)
        self.assertIn('RAM shortfall: 3.68 GiB.', text)
        self.assertEqual(caught.exception.details['insufficient'], ['ram'])
        # Initial sample + the full bounded re-measurement window.
        self.assertEqual(detect.calls, 1 + generate.RAM_REMEASURE_ATTEMPTS)
        row = caught.exception.resource_planning[-1]
        self.assertFalse(row['ram_remeasurement']['admitted'])
        self.assertEqual(len(row['ram_remeasurement']['samples']),
                         generate.RAM_REMEASURE_ATTEMPTS)

    def test_gpu_shortfall_never_remeasures(self):
        # RAM dips AND the GPU is short: not a RAM-only refusal, so the
        # planner refuses on the first sample exactly as before.
        detect = ScriptedDetect([hardware(DIP, vram_free=int(1.0 * GiB)),
                                 hardware(RECOVERED)])
        with self.assertRaises(policy.ResourceBudgetError) as caught:
            plan(detect)
        self.assertIn('gpu', caught.exception.details['insufficient'])
        self.assertEqual(detect.calls, 1)
        self.assertNotIn('ram_remeasurement', caught.exception.resource_planning[-1])

    def test_pure_gpu_shortfall_never_remeasures(self):
        detect = ScriptedDetect([hardware(RECOVERED, vram_free=int(1.0 * GiB)),
                                 hardware(RECOVERED)])
        with self.assertRaises(policy.ResourceBudgetError) as caught:
            plan(detect)
        self.assertEqual(caught.exception.details['insufficient'], ['gpu'])
        self.assertEqual(detect.calls, 1)

    def test_healthy_first_sample_never_remeasures(self):
        detect = ScriptedDetect([hardware(RECOVERED)])
        (_, _, profile), evidence = plan(detect)
        self.assertIn('engine', profile)
        self.assertEqual(detect.calls, 1)
        self.assertNotIn('ram_remeasurement', evidence[-1])


class RetentionCreditUntouchedTests(unittest.TestCase):

    def test_demonstrated_ram_still_cannot_admit(self):
        # The retention credit's own law: it sizes the weight cache
        # only. A demonstrated peak does not raise admission, before
        # or after this PR.
        with self.assertRaises(policy.ResourceBudgetError):
            policy.choose(hardware(DIP), canvas=geometry(832, 480, frames=121),
                          stage='encoding', available_backends={'cudnn'},
                          demonstrated_ram_bytes=int(20 * GiB))

    def test_demonstrated_ram_still_sizes_retention_only(self):
        selected = policy.choose(hardware(RECOVERED),
                                 canvas=geometry(832, 480, frames=121),
                                 stage='generation', available_backends={'cudnn'},
                                 demonstrated_ram_bytes=int(24 * GiB))
        notes = '\n'.join(selected.notes)
        # The retention note's own wording: the cache may keep the
        # demonstrated figure, while budget and admission use the
        # reported one.
        self.assertIn('may keep 24.00 GiB', notes)
        self.assertIn('admission still use the reported figure', notes)
        # The admission budget itself is the plain measured budget.
        budget = policy.resource_budget(hardware(RECOVERED))
        self.assertEqual(selected.ram_budget_bytes, budget['ram_budget_bytes'])


if __name__ == '__main__':
    unittest.main()
