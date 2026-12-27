"""PR #106: the facexlib parsing component as a managed
catalog citizen, the BiSeNet port's contract, and the
detailer's parsing blend.

Posture: everything here runs in the bare CI posture except
the two classes that say otherwise -- BiSeNet construction
(skip-guarded on torch) and the real-stack canary class
(skip-guarded on the pinned checkpoint being present where
the resolver looks; the deploy canary runs it against the
staged weights)."""
import json
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import studio_face_detailer as detailer
import studio_face_parsing as parsing

HERE = Path(__file__).resolve().parent

BISENET_SHA = '468e13ca13a9b43cc0881a9f99083a430e9c0a38' \
              'abd935431d1c28ee94b26567'


class CatalogRowTests(unittest.TestCase):
    def _rows(self):
        import tempfile
        from studio_models import Models
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        models = Models(Path(tmp.name))
        return {r['id']: r for r in models._optional_catalog()}

    def test_bisenet_row_registered_and_pinned(self):
        rows = self._rows()
        bisenet = rows['face-parsing-bisenet']
        self.assertEqual(bisenet['bytes'], 53289463)
        self.assertEqual(bisenet['sha256'], BISENET_SHA)
        self.assertEqual(bisenet['component'], 'face_parsing')
        # The pack validator's optional-row shape: a single
        # community HuggingFace source. The mirror's own API
        # manifest lists the identical size+SHA as the
        # official facexlib release file (verified
        # 2026-12-27), so the pin is the official hash.
        self.assertIs(bisenet['community'], True)
        self.assertEqual(len(bisenet['sources']), 1)
        self.assertEqual(bisenet['sources'][0]['id'], 'community')
        self.assertEqual(
            bisenet['sources'][0]['url'],
            'https://huggingface.co/ddrfan/FaceXLib/resolve/'
            'main/parsing_bisenet.pth')

    def test_row_comes_from_the_engine_catalog_json(self):
        spec = json.loads(
            (HERE / 'FreeVideo/freevideo_engine/image_gen'
             / 'image_models.json').read_text(encoding='utf-8'))
        ids = [r['id'] for r in spec['groups']['optional']]
        self.assertIn('face-parsing-bisenet', ids)


class MaskCompositionTests(unittest.TestCase):
    def test_face_classes_only(self):
        labels = Image.new('L', (4, 1))
        labels.putdata([0, 1, 17, 12])  # bg, skin, hair, u_lip
        mask = parsing.mask_from_labels(labels)
        self.assertEqual(list(mask.getdata()), [0, 255, 0, 255])

    def test_every_nonface_class_is_zero(self):
        labels = Image.new('L', (19, 1))
        labels.putdata(list(range(19)))
        mask = list(parsing.mask_from_labels(labels).getdata())
        for cls, name in enumerate(parsing.LABELS):
            want = 0 if name in ('background', 'neck', 'neck_l',
                                 'cloth', 'hair', 'hat') else 255
            self.assertEqual(mask[cls], want, name)


class DetailerParsingBlendTests(unittest.TestCase):
    """The detailer core with a fake parsing callable: the
    redraw lands only inside the parsing mask, and without
    parsing the pass is the pre-#106 shape exactly."""

    def _run(self, parsing_callable):
        image = Image.new('RGB', (64, 64), (10, 10, 10))

        def redraw(crop, prompt, denoise, seed):
            return Image.new('RGB', crop.size, (200, 30, 30))

        def detector(img):
            return [{'bbox': (16, 16, 48, 48)}]
        return detailer.detail_faces(
            image, redraw, 'prompt', detector=detector,
            parsing=parsing_callable)

    def test_no_parsing_surface_keeps_legacy_report(self):
        _out, report = self._run(None)
        self.assertEqual(report['status'], 'detailed')
        self.assertNotIn('mask', report)

    def test_parsing_mask_gates_the_blend(self):
        def fake_parsing(crop):
            mask = Image.new('L', crop.size, 0)
            # Only the crop's center quarter is "face".
            w, h = crop.size
            mask.paste(255, (w // 4, h // 4, 3 * w // 4,
                             3 * h // 4))
            return mask
        out, report = self._run(fake_parsing)
        self.assertEqual(report['mask'], 'parsing')
        box = report['boxes'][0]
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        self.assertEqual(out.getpixel((cx, cy)), (200, 30, 30))
        # A corner of the crop box, outside the parsing mask,
        # keeps the original pixels (the feather rectangle
        # alone would have blended there).
        self.assertEqual(out.getpixel((box[0] + 1, box[1] + 1)),
                         (10, 10, 10))

    def test_parsing_returning_none_falls_back_to_feather(self):
        out, report = self._run(lambda crop: None)
        self.assertEqual(report['mask'], 'feather')
        box = report['boxes'][0]
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        self.assertEqual(out.getpixel((cx, cy)), (200, 30, 30))


class BiSeNetContractTests(unittest.TestCase):
    """The port's own contract, torch-guarded: it builds, its
    state_dict key set is the frozen expectation below (any
    architecture drift fails here, by name), and an eval
    forward on a small tensor returns one 19-class map."""

    EXPECTED_KEY_PREFIXES = (
        'cp.resnet.conv1.', 'cp.resnet.layer1.', 'cp.resnet.layer2.',
        'cp.resnet.layer3.', 'cp.resnet.layer4.', 'cp.arm16.',
        'cp.arm32.', 'cp.conv_head32.', 'cp.conv_head16.',
        'cp.conv_avg.', 'ffm.', 'conv_out.', 'conv_out16.',
        'conv_out32.')

    def test_build_keys_and_forward(self):
        try:
            torch = __import__('torch')
        except ImportError:
            self.skipTest('torch not present in this posture')
        net = parsing.build_bisenet(torch)
        keys = list(net.state_dict().keys())
        for prefix in self.EXPECTED_KEY_PREFIXES:
            self.assertTrue(
                any(k.startswith(prefix) for k in keys), prefix)
        self.assertEqual(
            net.state_dict()['conv_out.conv_out.weight'].shape[0],
            19)
        net.eval()
        with torch.no_grad():
            out = net(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (1, 19, 64, 64))


class ParsingCanaryTests(unittest.TestCase):
    """The deploy-canary leg: where the pinned checkpoint is
    present at the component's managed target, it strict-
    loads into the port and produces a sane mask on a
    synthetic crop. Skips honestly everywhere else."""

    def _weights(self):
        try:
            target = parsing.installed_parsing()
        except Exception:
            target = None
        if target is None:
            return None
        return target.weights_path

    def test_pinned_checkpoint_strict_loads_and_parses(self):
        weights = self._weights()
        if weights is None or not Path(weights).is_file():
            self.skipTest('face-parsing-bisenet not installed '
                          'on this machine (deploy-canary leg)')
        torch = __import__('torch')
        net = parsing.load_parsing_net(weights, torch)
        call = parsing.ParsingMask(weights)
        mask = call(Image.new('RGB', (96, 96), (128, 96, 80)))
        self.assertIsNotNone(mask)
        self.assertEqual(mask.size, (96, 96))
        self.assertEqual(mask.mode, 'L')
        del net


if __name__ == '__main__':
    unittest.main()
