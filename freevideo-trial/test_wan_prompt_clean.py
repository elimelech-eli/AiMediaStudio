"""PR #86 construction test: the vendored Wan I2V pipeline's own
prompt cleaning must be able to RUN in an env the Studio
provisions -- no weights, no GPU, just the call that died live.

Origin (2026-12-25): job 2d974020 routed, loaded and testified
correctly (task 'ti2v', the keeper frame aboard, spec
video-wan22-ti2v-5b) and then failed in 4 seconds with
``NameError: name 'ftfy' is not defined``. The vendored
diffusers' pipeline_wan_i2v.py imports ftfy CONDITIONALLY
(:44-45, ``if is_ftfy_available(): import ftfy``) but calls it
UNGUARDED in basic_clean (:97, ``text = ftfy.fix_text(text)``);
its T2V sibling pipeline_wan.py guards the identical call
(:79-80). ftfy was never installed in the unified env: the
vendored diffusers is installed WITHOUT its dependency closure
(the gguf disease, PR #48), and diffusers declares ftfy with no
version constraint (setup.py _deps: bare "ftfy"; the published
metadata carries it only under the test/dev extras), so no
resolver ever brought it in. The cure is the pin (ftfy==6.3.1,
ftfy's current stable release, PyPI 2024-10-26) in the same
files gguf is pinned in -- never an edit to the vendored file
(install.py prepare_diffusers regenerates it from the patch
set) and never a hand-install into the live env.

WHAT EACH LEG PROVES, stated exactly:
- FtfyPinDeclarationTests (always on, pure stdlib file reads):
  the pin is DECLARED in every file gguf is pinned in. This is
  the same assertion the runtime-pins Node guard makes; the two
  are deliberately redundant -- the guard is the CI surface,
  this leg keeps the contract visible beside the construction
  leg it protects.
- WanPromptCleanConstructionTests (posture-limited): in an env
  where diffusers is importable, the vendored module's own
  availability probe must agree with its unguarded call, and
  basic_clean/prompt_clean must run on a dummy string. Where
  diffusers is absent (the bare CI interpreter, this VM), the
  leg SKIPS: absence there is the runner's posture, not the
  defect. The leg runs for real in the provisioned unified env
  (the deploy canary's surface) -- and in any env where
  diffusers is present but ftfy is not, it FAILS with the
  defect's own signature instead of skipping: that asymmetry
  is the point of the test.
"""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).parent
PIN_FILES = [
    HERE / 'FreeVideo' / 'pyproject.toml',
    HERE / 'FreeVideo' / 'constraints' / 'unified.txt',
    HERE / 'FreeVideo' / 'constraints' / 'windows-unified.txt',
    HERE / 'FreeVideo' / 'constraints' / 'windows-portable.txt',
]
GGUF_PIN = 'gguf==0.19.0'
FTFY_PIN = 'ftfy==6.3.1'


class FtfyPinDeclarationTests(unittest.TestCase):
    def test_ftfy_declared_in_every_gguf_pin_file(self):
        for file in PIN_FILES:
            text = file.read_text(encoding='utf-8')
            # The surface under test IS the gguf surface: a file
            # that lost its gguf pin has drifted from the premise,
            # and the ftfy assertion beside it would be vacuous.
            self.assertIn(GGUF_PIN, text,
                          '%s: the gguf pin surface itself moved'
                          % file)
            self.assertIn(FTFY_PIN, text,
                          '%s: %s is not declared; the vendored '
                          'diffusers ships without its dependency '
                          'closure, so an undeclared closure '
                          'package is a generation-time NameError '
                          'in pipeline_wan_i2v.basic_clean, not an '
                          'install error' % (file, FTFY_PIN))


class WanPromptCleanConstructionTests(unittest.TestCase):
    def test_prompt_clean_runs_where_diffusers_is_importable(self):
        if importlib.util.find_spec('diffusers') is None:
            self.skipTest(
                'diffusers is not importable in this posture '
                '(bare CI interpreter / this VM): the pin-'
                'declaration leg above and the runtime-pins Node '
                'guard are the always-on proof here; this leg '
                'runs for real in the provisioned unified env')
        from diffusers.utils import is_ftfy_available
        self.assertTrue(
            is_ftfy_available(),
            'diffusers is importable but ftfy is not: the '
            'vendored Wan I2V pipeline calls ftfy.fix_text '
            'unguarded in basic_clean and dies with NameError '
            'at generation time -- the PR #86 defect. The cure '
            'is the ftfy pin in the provisioning sources, '
            'installed by the installer refresh, never a '
            'hand-patch of the vendored file or the live env')
        from diffusers.pipelines.wan.pipeline_wan_i2v import (
            basic_clean, prompt_clean)
        # Already-clean input passes through unchanged; the
        # assertions are on the CALL not raising the NameError,
        # not on ftfy's normalization choices.
        self.assertEqual(basic_clean('hello'), 'hello')
        self.assertEqual(prompt_clean('hello world'), 'hello world')
        self.assertIsInstance(
            prompt_clean('  a prompt, with trailing space  '), str)


if __name__ == '__main__':
    unittest.main()
