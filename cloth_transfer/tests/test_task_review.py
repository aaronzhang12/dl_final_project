"""Offline fixtures only: these tests do not run a simulator or submit jobs."""

import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from cloth_transfer.analysis.task_review import _HTML, _card_fields, export_gallery, write_task_review


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')


class TaskReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.screen = self.root / 'roots' / 'batch' / 'screen'
        self.screen.mkdir(parents=True)
        self.ledger = {'batches': [{'token': 'batch', 'job_id': 123, 'state': 'COLLECTED'}]}

    def rows(self, task='fold', scores=((8, 2), (1, 7))):
        return [{'task': task, 'variant': 'v'+str(v), 'material': 'm'+str(m),
                 'repeat': repeat, 'valid': True, 'metrics': {'quality': quality},
                 'episode': 'episode '+str(m)+'-'+str(v)+'-'+str(repeat)}
                for repeat in range(2) for m, values in enumerate(scores)
                for v, quality in enumerate(values)]

    def write(self, rows, frame_count=3):
        (self.screen / 'summary.json').write_text(json.dumps(rows))
        for row in rows:
            episode = self.screen / row['episode']
            (episode / 'frames').mkdir(parents=True, exist_ok=True)
            frames = []
            for i in range(frame_count):
                name = 'frames/{:05d}.png'.format(i)
                (episode / name).write_bytes(PNG)
                frames.append({'path': name, 'time': i * .1, 'phase': 'setup' if i == 0 else 'motion'})
            (episode / 'manifest.json').write_text(json.dumps({
                'frames': frames, 'setup': {'pose': 'flat'}, 'settings': {'camera': 'fixed'},
                'task_config': {'commands': [{'target': [0, 1, 0]}]}}))
        return write_task_review(self.root, self.ledger)

    def payload(self):
        page = (self.root / 'index.html').read_text()
        return json.loads(page.split('<script id="review-data" type="application/json">')[1].split('</script>')[0])

    def test_no_cross_task_score_pooling(self):
        result = self.write(self.rows() + self.rows('drape', ((100, 900), (200, 800))))
        fold, drape = result['tasks']['fold'], result['tasks']['drape']
        self.assertEqual(fold['best_shared_variant'], 'v0')
        self.assertEqual(fold['exploratory_oracle_gain'], 3)
        self.assertEqual(drape['best_shared_variant'], 'v1')
        self.assertEqual(drape['exploratory_oracle_gain'], 0)
        self.assertEqual(fold['per_material']['m1']['ranking'][0]['variant'], 'v1')
        self.assertNotIn('exploratory_oracle_gain', result)
        self.assertEqual(json.loads((self.root / 'comparison.json').read_text()), result)

    def test_initial_task_prefers_hanging_laydown_with_safe_fallback(self):
        write_task_review(self.root, self.ledger)
        self.assertEqual(self.payload()['initial_task'], '')
        self.write(self.rows())
        self.assertEqual(self.payload()['initial_task'], 'fold')
        self.write(self.rows() + self.rows('hanging_laydown'))
        payload = self.payload()
        self.assertEqual(payload['initial_task'], 'hanging_laydown')
        self.assertEqual(len(payload['task_descriptions']), 8)
        self.assertIn("$('task').value=data.initial_task", (self.root / 'index.html').read_text())

    def test_null_error_does_not_create_spurious_warning(self):
        rows = self.rows()[:1]
        rows[0]['error'] = None
        self.write(rows)
        self.assertEqual(self.payload()['clips'][0]['error'], '')
        rows[0]['error'] = 'Actual collection error'
        self.write(rows)
        self.assertEqual(self.payload()['clips'][0]['error'], 'Actual collection error')

    def test_incomplete_identical_candidate_sets_required(self):
        for rows in (self.rows()[:-1], [r for r in self.rows() if not (r['material']=='m1' and r['variant']=='v1')]):
            with self.subTest(rows=len(rows)):
                result = self.write(rows)['tasks']['fold']
                self.assertEqual(result['status'], 'incomplete')
                self.assertNotIn('exploratory_oracle_gain', result)
                self.assertNotIn('shared_ranking', result)

    def test_invalid_nonfinite_and_duplicate_cells_block_comparison(self):
        for invalid in ('valid', 'nan', 'missing', 'duplicate'):
            rows = self.rows()
            if invalid == 'valid':
                rows[0]['valid'] = False
            elif invalid == 'nan':
                rows[0]['metrics']['quality'] = float('nan')
            elif invalid == 'missing':
                rows[0]['metrics'] = {}
            else:
                rows.append(dict(rows[0]))
            with self.subTest(invalid=invalid):
                result = self.write(rows)['tasks']['fold']
                self.assertEqual(result['status'], 'incomplete')
                self.assertNotIn('exploratory_oracle_gain', result)

    def test_relative_assets_offline_and_archive_allowlist(self):
        self.write(self.rows())
        payload = self.payload()
        for clip in payload['clips']:
            for frame in clip['frames']:
                self.assertTrue(frame['path'].startswith('roots/batch/screen/'))
                self.assertIn('%20', frame['path'])
                self.assertNotIn(str(self.root), frame['path'])
        (self.root / 'private.log').write_text('PRIVATE')
        (self.screen / 'unused.png').write_bytes(PNG)
        (self.root / 'source.py').write_text('PRIVATE')
        archive_path = export_gallery(self.root, self.root / 'gallery.zip')
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            self.assertIn('index.html', names)
            self.assertEqual(len(names), 1 + len(payload['clips']) * 3)
            self.assertTrue(all(name == 'index.html' or name.endswith('.png') for name in names))
            self.assertNotIn('roots/batch/screen/unused.png', names)
        page = (self.root / 'index.html').read_text()
        self.assertNotIn('fetch(', page)
        self.assertNotIn('innerHTML', page)
        self.assertIn('performance.now()', page)
        self.assertIn('Commands / task configuration', page)

    def test_missing_artifacts_and_queued_job(self):
        result = write_task_review(self.root, self.ledger)
        self.assertEqual(result['tasks'], {})
        self.assertTrue(result['unavailable_artifacts'])
        self.write(self.rows())
        (self.screen / self.rows()[0]['episode'] / 'manifest.json').unlink()
        result = write_task_review(self.root, self.ledger)
        self.assertTrue(self.payload()['clips'][0]['warnings'])
        self.assertEqual(result['tasks']['fold']['status'], 'complete')
        self.ledger['batches'].append({'token': 'queued', 'state': 'QUEUED'})
        result = write_task_review(self.root, self.ledger)
        self.assertEqual(result['tasks']['fold']['status'], 'incomplete')

    def test_frame_cap_preserves_endpoints_and_timestamps(self):
        self.write(self.rows()[:1], frame_count=251)
        clip = self.payload()['clips'][0]
        self.assertEqual(len(clip['frames']), 200)
        self.assertEqual(clip['available_frame_count'], 251)
        self.assertEqual(clip['frames'][0]['time'], 0)
        self.assertEqual(clip['frames'][-1]['time'], 25)

    def test_script_injection_is_data_only(self):
        attack = '</script><img src=x onerror=alert(1)>&\u2028'
        rows = self.rows(attack)
        rows[0]['material'] = attack
        rows[0]['error'] = attack
        self.write(rows)
        page = (self.root / 'index.html').read_text()
        self.assertNotIn(attack, page)
        self.assertEqual(self.payload()['clips'][0]['task'], attack)
        self.assertEqual(page.count('</script>'), 2)

    def test_paths_and_symlinks_cannot_escape_artifact_root(self):
        self.write(self.rows()[:1])
        episode = self.screen / self.rows()[0]['episode']
        outside = self.root / 'secret.png'
        outside.write_bytes(PNG)
        (episode / 'frames' / 'linked.png').symlink_to(outside)
        manifest = {'frames': [{'path': path, 'time': 0} for path in
                              ('../../../../secret.png', str(outside), 'frames/linked.png', 'frames/00000.png')]}
        (episode / 'manifest.json').write_text(json.dumps(manifest))
        write_task_review(self.root, self.ledger)
        clip = self.payload()['clips'][0]
        self.assertEqual(len(clip['frames']), 1)
        self.assertTrue(clip['warnings'])
        self.ledger['batches'].append({'token': '../escape', 'state': 'COLLECTED'})
        self.assertTrue(write_task_review(self.root, self.ledger)['unavailable_artifacts'])

    def test_export_revalidates_changed_symlinks(self):
        self.write(self.rows()[:1])
        frame = self.screen / self.rows()[0]['episode'] / 'frames/00000.png'
        with tempfile.TemporaryDirectory() as external:
            secret = Path(external) / 'secret.png'
            secret.write_bytes(PNG)
            frame.unlink()
            frame.symlink_to(secret)
            archive = export_gallery(self.root, self.root / 'gallery.zip')
            with zipfile.ZipFile(archive) as zipped:
                self.assertEqual(len(zipped.namelist()), 3)

    def test_smoke_renders_never_enter_or_block_comparison(self):
        expected = self.write(self.rows())['tasks']['fold']
        shutil.copytree(self.screen, self.root / 'roots/smoke/screen')
        self.ledger['batches'].append({'token': 'smoke', 'batch': 'smoke',
                                       'plan': {'cases': self.rows('other')}})
        result = write_task_review(self.root, self.ledger)
        self.assertEqual(result['tasks']['fold'], expected)
        self.assertNotIn('other', result['tasks'])
        smoke = [c for c in self.payload()['clips'] if c['smoke']]
        self.assertEqual(len(smoke), len(self.rows()))
        self.assertTrue(all(c['frames'] for c in smoke))
        shutil.rmtree(self.root / 'roots/smoke')
        self.assertEqual(write_task_review(self.root, self.ledger)['tasks']['fold'], expected)

    def test_smoke_only_is_not_numeric_evidence(self):
        self.ledger['batches'][0]['batch'] = 'smoke'
        result = self.write(self.rows())['tasks']['fold']
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['observed_cells'], 0)
        self.assertNotIn('exploratory_oracle_gain', result)

    def test_plan_detects_wholly_missing_variant_and_task(self):
        planned = self.rows() + self.rows('planned_only')
        self.ledger['batches'][0]['plan'] = {'cases': planned}
        result = self.write([r for r in self.rows() if r['variant'] == 'v0'])
        for task in ('fold', 'planned_only'):
            self.assertEqual(result['tasks'][task]['status'], 'incomplete')
            self.assertTrue(result['tasks'][task]['missing_planned_cells'])
        self.assertEqual(result['tasks']['fold']['expected_cells'], 8)

    def test_pending_other_task_does_not_block_complete_task(self):
        self.ledger['batches'][0]['plan'] = {'cases': self.rows()}
        self.ledger['batches'].append({'token': 'pending', 'state': 'PENDING',
                                       'plan': {'cases': self.rows('hanging_fold')}})
        result = self.write(self.rows())
        self.assertEqual(result['tasks']['fold']['status'], 'complete')
        self.assertEqual(result['tasks']['hanging_fold']['status'], 'incomplete')
        # A missing planned repeat for the same task must still block comparison.
        self.ledger['batches'][1]['plan']['cases'] = [dict(r, repeat=2) for r in self.rows()]
        result = write_task_review(self.root, self.ledger)
        self.assertEqual(result['tasks']['fold']['status'], 'incomplete')
        self.assertTrue(result['tasks']['fold']['missing_planned_cells'])

    def test_manifest_warnings_and_motion_start_survive_frame_cap(self):
        rows = self.rows('second_fold')[:1]
        self.write(rows, frame_count=251)
        path = self.screen / rows[0]['episode'] / 'manifest.json'
        record = json.loads(path.read_text())
        record.update(task_start_time=8.03, warnings=[
            'Actual grasp mismatch: expected 42, attached 17',
            {'actual_grasp_mismatch': True, 'message': '</script><img onerror=alert(1)>'}])
        path.write_text(json.dumps(record))
        write_task_review(self.root, self.ledger)
        clip = self.payload()['clips'][0]
        self.assertEqual(clip['task_start_time'], 8.03)
        self.assertIn(record['warnings'][0], clip['warnings'])
        self.assertTrue(any('actual_grasp_mismatch' in warning for warning in clip['warnings']))
        self.assertEqual(len(clip['frames']), 200)
        self.assertIn(8.0, [frame['time'] for frame in clip['frames']])
        self.assertIn(8.1, [frame['time'] for frame in clip['frames']])
        page = (self.root / 'index.html').read_text()
        self.assertNotIn('</script><img', page)
        descriptions = self.payload()['task_descriptions']
        self.assertEqual(len(descriptions), 8)
        self.assertIn('ONE-PARTICLE', descriptions['second_fold']['setup'])
        self.assertIn('NOT a multilayer', descriptions['second_fold']['caveats'])
        self.assertIn('before the drop', descriptions['raised_release']['setup'])

    @unittest.skipUnless(shutil.which('node'), 'Node needed to execute browser timing helpers')
    def test_javascript_motion_sync_and_full_setup_timeline(self):
        script = _HTML.split('<script>')[1].split('</script>')[0]
        checked = subprocess.run([shutil.which('node'), '--check'], input=script,
                                 text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        helpers = script[script.index('function offset('):script.index('function show(')]
        probe = """
const assert=require('assert');let mode='motion';const $=()=>({value:mode});
""" + helpers + """
const a={task_start_time:3,frames:[{time:0},{time:3},{time:4},{time:5}]};
const b={task_start_time:8,frames:[{time:0},{time:8},{time:9},{time:10}]};
assert.equal(frameAt(a,0,false).time,3);assert.equal(frameAt(b,0,false).time,8);
assert.equal(frameAt(a,1,false).time,4);assert.equal(frameAt(b,1,false).time,9);
assert.equal(frameAt(a,20,false).time,5);assert.equal(frameAt(b,0,true).time,10);
mode='full';assert.equal(frameAt(a,0,false).time,0);assert.equal(frameAt(b,0,false).time,0);
assert.equal(frameAt(a,4,false).time,4);assert.equal(frameAt(b,4,false).time,0);
"""
        result = subprocess.run([shutil.which('node')], input=probe, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_card_parameters_stiffness_and_normalized_diagnostics(self):
        rows = self.rows()[:1]
        self.write(rows)
        path = self.screen / rows[0]['episode'] / 'manifest.json'
        record = json.loads(path.read_text())
        record['task_config'].update(duration=.7, arc=.18, forward=0,
                                     release_height=.04, stiffness=[.8, 1, .9])
        record['settings']['bend_stiffness'] = .5
        record['metrics'] = {'corner_error': .02, 'initial_width': .4, 'footprint_iou': .75}
        path.write_text(json.dumps(record))
        write_task_review(self.root, self.ledger)
        fields = self.payload()['clips'][0]['card_fields']
        self.assertEqual(fields['duration'], .7)
        self.assertEqual(fields['forward'], 0)
        self.assertEqual([fields[k] for k in ('stretch', 'bend', 'shear')], [.8, .5, .9])
        self.assertAlmostEqual(fields['corner_error_over_width'], .05)
        self.assertEqual(fields['footprint_iou'], .75)
        for width in (None, 0, -1, float('nan')):
            self.assertIsNone(_card_fields({}, {'initial_width': width, 'corner_error': .02})[
                'corner_error_over_width'])
        self.assertIsNone(_card_fields({}, {})['duration'])
        page = (self.root / 'index.html').read_text()
        self.assertIn('repeat(4,minmax(0,1fr))', page)
        self.assertIn('repeat(2,minmax(0,1fr))', page)
        self.assertIn('grid-template-columns:minmax(0,1fr)', page)
        self.assertIn('id="hide-smoke" type="checkbox" checked', page)
        self.assertIn("link.target='_blank'", page)
        self.assertIn("link.setAttribute('href',frame.path)", page)

    @unittest.skipUnless(shutil.which('node'), 'Node needed to execute gallery helpers')
    def test_smoke_visibility_and_card_labels(self):
        script = _HTML.split('<script>')[1].split('</script>')[0]
        helpers = script[script.index('function visibleClips('):script.index('function taskHelp(')]
        probe = "const assert=require('assert');\n" + helpers + """
const smoke={smoke:true,material:'firm'}, regular={smoke:false,material:'soft'};
assert.deepEqual(visibleClips([smoke,regular],true),[regular]);
assert.deepEqual(visibleClips([smoke,regular],false),[smoke,regular]);
assert.deepEqual(visibleClips([smoke],true),[smoke]);
assert.deepEqual(visibleClips([],true),[]);
const pool=[smoke,regular].filter(c=>c.material==='soft');
assert.deepEqual(visibleClips(pool,true),[regular]);
const text=cardText({duration:.7,arc:.18,forward:0,release_height:.04,
stretch:.8,bend:1,shear:.9,corner_error_over_width:.05,footprint_iou:.75}).join('\n');
assert(text.includes('forward 0 units'));assert(text.includes('Duration 0.7 s'));
assert(text.includes('Corner error / width 0.05'));assert(text.includes('footprint IoU 0.75'));
assert(cardText({}).join(' ').includes('unavailable'));
"""
        # Preserve a JavaScript escape inside this Python triple-quoted fixture.
        probe = probe.replace("join('\n')", "join('\\n')")
        result = subprocess.run([shutil.which('node')], input=probe, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
