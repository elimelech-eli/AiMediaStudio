"""Act registry in TrainingService.status() (PR #142).

The registry PR #141 built had no client read path:
act_registry/resolve_act were server-side only, so
Vixen's act picker would have needed a page-local
copy of the definitions -- a copy that drifts.
status() now carries 'acts', sourced from the same
act_registry the queue's dispatch expansion reads,
in the registry's own shape (act name -> ordered
[{id, scale}]).

Status is fail-soft everywhere, so the entry is
fail-soft too: a broken registry file degrades to
an empty map PLUS an 'acts_error' marker naming the
fault -- never a raise that takes down the whole
status response, never a silent empty that reads as
'no acts defined'. Dispatch keeps the hard edge:
resolve_act raising there is unchanged, and one pin
below proves the two postures side by side on the
same broken file.
"""
import json
import tempfile
import unittest
from pathlib import Path

import studio_training as tr


class ActsStatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.service = tr.TrainingService(self.root, thermal=None,
                                          psutil_module=None)

    def write_acts(self, text):
        (self.root / 'acts.json').write_text(text, encoding='utf-8')

    def test_healthy_registry_serves_in_registry_shape(self):
        self.write_acts(json.dumps(
            {'doggy': [{'id': 'doggy-h3', 'scale': 0.8},
                       {'id': 'hmnsfw-v4-h3', 'scale': 0.7}],
             'blowjob': [{'id': 'bj-h3'}]}))
        status = self.service.status()
        self.assertEqual(status['acts'], {
            'doggy': [{'id': 'doggy-h3', 'scale': 0.8},
                      {'id': 'hmnsfw-v4-h3', 'scale': 0.7}],
            'blowjob': [{'id': 'bj-h3'}]})
        self.assertNotIn('acts_error', status)

    def test_no_registry_file_is_an_empty_map_without_a_marker(self):
        status = self.service.status()
        self.assertEqual(status['acts'], {})
        self.assertNotIn('acts_error', status)

    def test_broken_registry_degrades_with_a_named_marker(self):
        self.write_acts('{not json')
        status = self.service.status()
        self.assertEqual(status['acts'], {})
        self.assertIn('could not be read', status['acts_error'])
        # The rest of status serves intact.
        self.assertIn('catalog', status)
        self.assertIn('datasets', status)
        self.assertIn('defaults', status)

    def test_non_object_registry_degrades_with_a_named_marker(self):
        self.write_acts(json.dumps(['doggy']))
        status = self.service.status()
        self.assertEqual(status['acts'], {})
        self.assertIn('must be a JSON object', status['acts_error'])

    def test_dispatch_keeps_the_hard_edge_on_the_same_file(self):
        # The two postures, one broken file: status
        # degrades and names it; resolve_act (the
        # dispatch path) still raises.
        self.write_acts('{not json')
        self.assertIn('acts_error', self.service.status())
        with self.assertRaisesRegex(ValueError, 'could not be read'):
            tr.resolve_act(self.root, 'doggy')


if __name__ == '__main__':
    unittest.main()
