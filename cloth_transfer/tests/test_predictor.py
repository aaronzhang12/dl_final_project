import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from cloth_transfer.data.features import file_hash
from cloth_transfer.data.learning import ACTION_FIELDS, load_fold_cache
from cloth_transfer.models.quality_predictor import QualityPredictor
from cloth_transfer.evaluation.selection import selection_metrics

ROOT = Path(__file__).resolve().parents[1]


class PredictorTests(unittest.TestCase):
    def test_static_ignores_probe_and_material_and_gru_is_detached(self):
        image, action = torch.randn(3, 1920), torch.randn(3, 9)
        material = torch.randn(3, 8, requires_grad=True)
        static = QualityPredictor(9)
        self.assertTrue(torch.equal(static(image, action), static(image, action, material)))
        model = QualityPredictor(9, "probe_gru")
        model(image, action, material).sum().backward()
        self.assertIsNone(material.grad)
        self.assertIsNotNone(model.output.weight.grad)
        pooled = QualityPredictor(9, "pooled_video")
        probes = torch.randn(3, 2, 32, 1920)
        self.assertTrue(torch.allclose(pooled(image, action, probes=probes), pooled(image, action, probes=probes.flip(2)), atol=1e-6))

    def test_manifest_rejects_wrong_material_and_post_motion_image(self):
        import copy
        sys.path.insert(0, str(ROOT/'scripts'))
        from cache_comparison import validate_manifest
        frames=[dict(path=str(i)+'.png',sha256='fixture',time=1.8*i/31) for i in range(32)]
        probe=dict(stiffness=[.8,1.,.9],protocol_sha256='fixed',appearance_seed=1,frames=frames)
        context=dict(material_id='a',context_id='0',split='train',stiffness=[.8,1.,.9],task_start_time=3.01,
                     image=dict(time=3.01,crop=[0,30,480,510]),probes={'lift':copy.deepcopy(probe),'pull':copy.deepcopy(probe)})
        manifest=dict(schema_version=1,status='reviewed',contexts=[context],folds=[],probe_protocol_sha256={'lift':'fixed','pull':'fixed'})
        validate_manifest(manifest)
        context['probes']['lift']['stiffness']=[.8,1.,.6]
        with self.assertRaisesRegex(ValueError,'Mismatched probe'):
            validate_manifest(manifest)
        context['probes']['lift']['stiffness']=[.8,1.,.9]
        context['image']['time']=4.
        with self.assertRaisesRegex(ValueError,'Post-motion'):
            validate_manifest(manifest)

    def test_selection_uses_predictions_not_oracle(self):
        rows = [dict(material_id='a', context_id='0', candidate_id=c, quality=q) for c,q in [('bad',-1.),('good',0.)]]
        report = selection_metrics(rows, [2., 1.], 'good')
        self.assertEqual(report['mean_regret'], 1.)
        self.assertEqual(report['mean_quality'], -1.)
        with self.assertRaises(ValueError):
            selection_metrics(rows+rows, [0]*4, 'good')

    def test_training_fixture_and_leakage_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            rng = np.random.default_rng(0)
            for split in ('train','validation'):
                for m in range(2):
                    material = split+str(m)
                    path = root/(material+'.npz')
                    np.savez(path, image=rng.normal(size=1920).astype('float32'), probes=rng.normal(size=(2,32,1920)).astype('float32'))
                    for c in range(2):
                        rows.append(dict(episode_id=material+str(c), material_id=material, context_id='0', candidate_id=str(c), split=split,
                                         path=path.name, sha256=file_hash(path), action=[float(c)]+[0.]*8, quality=float(-c)))
            index = root/'index.json'
            index.write_text(json.dumps(dict(synthetic_fixture=True, action_fields=list(ACTION_FIELDS), records=rows)))
            from cloth_transfer.models.material_encoder import MaterialEncoder
            encoder_path = root/'encoder.pt'
            torch.save({'model': MaterialEncoder().state_dict(), 'validation': {'minimum_std': .2},
                        'cache_provenance': {'records': [{'material_id': r['material_id'], 'split': r['split']} for r in rows]}},encoder_path)
            for method in ('image_only','pooled_video','probe_gru'):
                result = subprocess.run([sys.executable,str(ROOT/'scripts/train_predictor.py'),'--cache-index',str(index),'--output',str(root/method),'--method',method,'--epochs','2','--encoder',str(encoder_path)],capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                self.assertEqual(result.returncode,0,result.stderr)
                ckpt = torch.load(root/method/'predictor.pt',weights_only=True)
                self.assertTrue(ckpt['synthetic_fixture'])
                self.assertEqual(ckpt['action_mean'][0], .5)
            rows[0]['split']='test'
            index.write_text(json.dumps(dict(action_fields=list(ACTION_FIELDS),records=rows)))
            with self.assertRaisesRegex(ValueError,'train/validation'):
                load_fold_cache(index)
            rows[0]['split']='validation'
            index.write_text(json.dumps(dict(action_fields=list(ACTION_FIELDS),records=rows)))
            with self.assertRaisesRegex(ValueError,'split leakage'):
                load_fold_cache(index)

if __name__ == '__main__':
    unittest.main()
