"""Synthetic CPU checks only. No fitting, real audio or pretrained weights."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from experiments.audio_only_v2.common import configuration, HERE, save
from experiments.audio_only_v2.dataset import labels_at, gold_events, splits, window, Normalizer, samples, IGNORE
from experiments.audio_only_v2.models.networks import Network, Pool
from experiments.audio_only_v2.metrics import event_counts, aggregate_event, classification, paired_bootstrap
from experiments.audio_only_v2.decoding import decode, decode_stream, evaluate
from experiments.audio_only_v2.plans import candidates
from experiments.audio_only_v2.select import validation_score, select_candidates
from experiments.audio_only_v2.generate_report import build_report
from experiments.audio_only_v2.infer import infer_signal
from experiments.audio_only_v2.training import balanced_subset, fit, save_bundle
from experiments.audio_only.runtime import atomic_checkpoint

MAP = {'S':'S','FH':'F','FL':'F','FM':'F'}


def record(events=None):
    return dict(id=1, duration=2., none_intervals=[[0.,.2]], reviewed_intervals=[], events=events or [])


def event(time, label):
    return dict(time=time, start=time-.025, end=time+.025, label=label)


class TargetsTests(unittest.TestCase):
    def test_exact_mapping_and_unknown_mask(self):
        r=record([event(.5,'S'),event(.8,'FL'),event(1.,'FR')])
        np.testing.assert_array_equal(labels_at(r,[.1,.3,.5,.8,1.],MAP),[0,IGNORE,1,2,IGNORE])

    def test_other_sign_overrides_reviewed_background(self):
        r=record([event(.5,'H')]); r['reviewed_intervals']=[[0,1.]]
        self.assertEqual(labels_at(r,[.5],MAP)[0],IGNORE)

    def test_conflicts_ignore_and_gold_exclusion(self):
        r=record([event(.5,'S'),event(.5,'FM')])
        self.assertEqual(labels_at(r,[.5],MAP)[0],IGNORE)
        self.assertEqual(gold_events(r,MAP),[])

    def test_positive_conflict_with_explicit_none(self):
        r=record([event(.1,'S')])
        self.assertEqual(labels_at(r,[.1],MAP)[0],IGNORE)

    def test_window_center_and_edge_replication(self):
        x=np.arange(100,dtype=np.float32)[:,None]
        for context in (.3,.5,1.,3.):
            w=window(x,25,context)
            self.assertEqual(w.shape[0]%2,1)
            self.assertEqual(w[len(w)//2,0],25)
        self.assertEqual(window(x,0,.3)[0,0],0)
        self.assertEqual(window(x,99,.3)[-1,0],99)

    def test_target_time_equals_window_center(self):
        cfg=configuration(mode='detection'); r=record([event(.4,'S')]); x=np.arange(100)[:,None].repeat(3,1)
        rows,_=samples({1:r},{1:x},cfg,'detection',class_map=MAP)
        self.assertIn((1,20,1),rows)
        self.assertTrue(all(y!=IGNORE for _,_,y in rows))

    def test_oracle_has_only_sf_and_no_negative(self):
        cfg=configuration(); r=record([event(.4,'S'),event(.8,'FH'),event(1.2,'H')])
        rows,_=samples({1:r},{1:np.zeros((100,3))},cfg,'oracle',class_map=MAP)
        self.assertEqual([y for _,_,y in rows],[0,1])

    def test_group_integrity_with_duplicates(self):
        rs={i:dict(pcm_sha256=str(i)) for i in range(1,13)}
        for split in splits(rs,configuration(),[[1,2]]):
            for name in ('train','test','inner_train','validation'):
                self.assertEqual(1 in split[name],2 in split[name])
            self.assertFalse(set(split['train']) & set(split['test']))
            self.assertFalse(set(split['inner_train']) & set(split['validation']))

    def test_f0_missing_not_real_zero_and_no_validation_fit(self):
        train=np.array([[7.,0,1,2],[9.,2,1,4],[0,0,0,8]],dtype=np.float32)
        norm=Normalizer('F2').fit({1:train},{1:np.ones(3,bool)})
        self.assertEqual(norm.mean[0],8.)
        self.assertEqual(norm.mean[2],0.)
        before=norm.mean.copy(); z=norm.transform(np.array([[100,4,1,99],[0,0,0,7]],np.float32))
        np.testing.assert_array_equal(before,norm.mean)
        np.testing.assert_array_equal(z[1,:3],[0,0,0])
        self.assertTrue(np.isfinite(z).all())


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shapes_all_small_encoders_and_pooling(self):
        for arch in ('M2','M3','M4','M5'):
            for pool in ('mean','center','attention'):
                cfg=configuration(architecture=arch,pooling=pool,width=8,hidden=4,attention_heads=2,dropout=0.)
                model=Network(cfg,6,3).eval()
                with torch.inference_mode(): output=model(torch.randn(2,15,6))
                self.assertEqual(tuple(output.shape),(2,3))
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_conv_preserves_time_index(self):
        cfg=configuration(architecture='M2',width=2,pooling='center',dropout=0.)
        model=Network(cfg,1,3).eval()
        with torch.no_grad():
            for layer in (model.conv[0],model.conv[3]): layer.weight.zero_(); layer.bias.zero_()
            model.conv[0].weight[:,0,1]=1
            model.conv[3].weight[0,0,1]=1; model.conv[3].weight[1,1,1]=1
        x=torch.arange(15,dtype=torch.float32)[None,:,None]
        with torch.inference_mode(): z=model.encode(x)
        self.assertEqual(z.shape[1],15)
        np.testing.assert_allclose(model.pool(z).numpy(),[[7,7]])

    def test_center_cnn_cannot_use_far_frames(self):
        model=Network(configuration(architecture='M2',pooling='center',dropout=0.,width=8),3,3).eval()
        x=torch.randn(1,51,3); changed=x.clone(); changed[:,:10]+=10
        with torch.inference_mode():
            np.testing.assert_allclose(model(x).numpy(),model(changed).numpy(),atol=1e-6)

    def test_context_does_not_change_parameter_count(self):
        for arch in ('M2','M3','M4'):
            a=Network(configuration(architecture=arch,context=.3),6,3)
            b=Network(configuration(architecture=arch,context=3.),6,3)
            self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))

    def test_attention_zero_scores_equal_mean(self):
        pool=Pool(4,'attention')
        with torch.no_grad():
            for p in pool.parameters(): p.zero_()
        x=torch.randn(2,5,4)
        with torch.inference_mode(): torch.testing.assert_close(pool(x),x.mean(1))

    def test_even_windows_rejected(self):
        model=Network(configuration(architecture='M2'),3,3)
        with self.assertRaises(ValueError): model(torch.zeros(1,10,3))


class MetricsTests(unittest.TestCase):
    def test_wrong_class_is_detection_tp_and_class_error(self):
        c=event_counts([event(.5,'S')],[event(.52,'F')],.1)
        self.assertEqual(c['detection'],[1,0,0])
        self.assertEqual(c['table']['S'][2],1)
        self.assertEqual(c['table']['F'][1],1)
        self.assertAlmostEqual(c['localization_errors'][0],.02)

    def test_duplicate_predictions_and_missed_events(self):
        c=event_counts([event(.5,'S'),event(1.,'F')],[event(.5,'S'),event(.52,'S')],.1)
        self.assertEqual(c['detection'],[1,1,1])
        self.assertEqual(aggregate_event([c])['micro']['f1'],.5)

    def test_tolerance_sensitivity_and_absent_support(self):
        a=[event(.5,'S')]; b=[event(.58,'S')]
        self.assertEqual(event_counts(a,b,.05)['detection'][0],0)
        self.assertEqual(event_counts(a,b,.1)['detection'][0],1)
        self.assertIsNone(aggregate_event([event_counts(a,b,.1)])['per_class']['F']['f1'])

    def test_classification_metrics(self):
        m=classification([0,0,1,1],[0,1,1,1],['S','F'])
        self.assertEqual(m['accuracy'],.75)
        self.assertEqual(m['balanced_accuracy'],.75)
        self.assertEqual(m['confusion_matrix'],[[1.,1.],[0.,2.]])

    def test_bootstrap_paired_identical_is_zero(self):
        rows={'1':event_counts([event(.5,'S')],[event(.5,'S')]),'2':event_counts([event(.8,'F')],[])}
        result=paired_bootstrap(rows,rows,'detection',20)
        self.assertEqual(result['ci95'],[0.,0.])

    def test_legacy_segments_and_peak_nms(self):
        p=np.array([[.9,.05,.05],[.1,.8,.1],[.2,.7,.1],[.9,.05,.05],[.1,.1,.8]])
        times=np.arange(5)*.04
        cfg=dict(method='legacy',threshold_s=.5,threshold_f=.5,event_threshold=.5,smooth_seconds=0.,min_distance=0.)
        events=decode(p,times,cfg)
        self.assertEqual([e['label'] for e in events],['S','F'])
        cfg.update(method='peaks',min_distance=.2)
        self.assertEqual(len(decode(p,times,cfg)),1)

    def test_two_stage_classifies_detector_positions(self):
        stream=dict(times=np.array([0.,.04,.08]),detector=np.array([[.9,.1],[.1,.9],[.9,.1]]),classifier=np.array([[.9,.1],[.1,.9],[.9,.1]]))
        cfg=dict(method='peaks',threshold_s=.5,threshold_f=.5,event_threshold=.5,smooth_seconds=0.,min_distance=0.)
        events=decode_stream(stream,cfg)
        self.assertEqual([(e['time'],e['label']) for e in events],[(.04,'F')])

    def test_predictions_in_unknown_region_not_false_positive(self):
        r=record([event(.5,'S')]); stream=dict(times=np.array([.5,1.5]),probabilities=np.array([[.1,.8,.1],[.1,.1,.8]]))
        cfg=dict(method='legacy',threshold_s=.5,threshold_f=.5,event_threshold=.5,smooth_seconds=0.,min_distance=0.)
        out=evaluate({1:stream},{1:r},MAP,.04,cfg)
        self.assertEqual(out['coverage']['1']['unscored_predictions'],1)
        self.assertEqual(out['metrics']['0.1']['detection']['f1'],1.)


class SafetyTests(unittest.TestCase):
    def test_progress_transitions_without_training(self):
        from experiments.audio_only_v2 import common
        with tempfile.TemporaryDirectory() as tmp, patch.object(common,'HERE',Path(tmp)):
            common.progress('synthetic','running',stage='inner')
            value=json.loads((Path(tmp)/'progress.json').read_text())
            self.assertTrue(value['training_started'])
            self.assertEqual(value['status'],'experiments_in_progress')
            common.progress('synthetic','interrupted',stage='inner')
            value=json.loads((Path(tmp)/'progress.json').read_text())
            self.assertEqual(value['runs']['synthetic']['status'],'interrupted')

    def test_selection_rejects_outer(self):
        with self.assertRaises(ValueError): validation_score(dict(stage='outer',status='completed'))

    def test_selection_ignores_better_outer(self):
        with tempfile.TemporaryDirectory(dir=HERE/'tests') as tmp:
            paths=[]
            for stage,score in [('inner',.2),('outer',.99)]:
                path=Path(tmp)/(stage+'.json')
                save(path,dict(stage=stage,status='completed',fold=0,study_fingerprint='same',config=dict(mode='oracle',architecture='M3',experiment='oracle'),evaluation=dict(metrics=dict(macro_f1=score))))
                paths.append(path)
            selected=select_candidates(paths,'oracle')
            self.assertEqual(selected['by_fold']['0']['M3']['validation_macro_f1'],.2)

    def test_plans_change_only_requested_factor(self):
        for experiment,factor in [('pooling','pooling'),('context','context'),('training','lr'),('features','features')]:
            configs=candidates(experiment,['M3'])
            controls=[{k:v for k,v in c.items() if k!=factor} for c in configs]
            self.assertTrue(all(v==controls[0] for v in controls))

    def test_overfit_subset_is_fixed_and_small(self):
        rows=[(1,i,i%2) for i in range(400)]
        a=balanced_subset(rows,150,17)
        self.assertEqual(len(a),150)
        self.assertEqual(a,balanced_subset(rows,150,17))

    def test_portable_checkpoint_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'last.pt'
            atomic_checkpoint(p,dict(weights=torch.ones(2),epoch=4))
            obj=torch.load(p,map_location='cpu',weights_only=True)
            self.assertEqual(obj['epoch'],4)
            self.assertEqual(obj['weights'].device.type,'cpu')

    def test_completed_stage_skips_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(Path(tmp)/'model.joblib',dict(signature='same',completed=True))
            with patch('experiments.audio_only_v2.training.samples',side_effect=AssertionError('Must not inspect training data')):
                value=fit({}, {}, [], [], {}, 'oracle', 17, tmp, 'same',torch.device('cpu'))
            self.assertTrue(value['completed'])

    def test_audio_inference_never_uses_annotations(self):
        cfg=configuration(mode='detection',architecture='M2')
        decoder=dict(method='legacy',threshold_s=.5,threshold_f=.5,event_threshold=.5,smooth_seconds=0.,min_distance=0.)
        pipeline=dict(mode='detection',config=cfg,model={},decoder=decoder)
        probabilities=np.array([[.9,.05,.05],[.1,.8,.1],[.9,.05,.05]])
        with patch('experiments.audio_only_v2.infer.legacy_features',return_value=np.zeros((5,47))), \
             patch('experiments.audio_only_v2.infer.predict',return_value=probabilities), \
             patch('experiments.audio_only_v2.dataset.load_annotations',side_effect=AssertionError('No labels at inference')):
            events,_=infer_signal(np.zeros(160),pipeline,torch.device('cpu'))
        self.assertEqual(events[0]['time'],.04)

    def test_empty_report_has_no_fabricated_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=build_report([],Path(tmp)/'report',repeats=5,error_limit=0)
            text=output.read_text(encoding='utf-8')
            self.assertIn('Эксперименты ещё не выполнены',text)
            self.assertEqual(json.loads((output.parent/'tables/summary.json').read_text()),{})

    def test_synthetic_inner_and_outer_orchestration_without_fitting(self):
        from experiments.audio_only_v2 import run as runner
        cfg=configuration(features='F1',architecture='M3',mode='oracle')
        records={n:dict(record([event(.5,'S'),event(.8,'FM')]),id=n,pcm_sha256=str(n)) for n in range(1,47)}
        def fake_fit(arrays, records, train, valid, config, task, seed, directory, signature, device, **kwargs):
            return dict(signature=signature,config=config,labels=['S','F'],best_epoch=1,history=[dict(learning_rate=.001)],parameters=1,seconds=0.)
        def fake_predict(bundle, arrays, rows, device):
            return np.eye(2)[[r[2] for r in rows]]
        with tempfile.TemporaryDirectory(dir=HERE/'tests') as tmp, \
             patch.object(runner,'HERE',Path(tmp)), patch.object(runner,'progress'), \
             patch.object(runner,'resolve_device',return_value=torch.device('cpu')), \
             patch.object(runner,'load_annotations',return_value=(records,{})), \
             patch.object(runner,'input_provenance',return_value={'synthetic':True}), \
             patch.object(runner,'load_arrays',side_effect=lambda ids,c:{n:np.zeros((100,3),np.float32) for n in ids}), \
             patch.object(runner,'fit',side_effect=fake_fit) as fitted, \
             patch.object(runner,'predict',side_effect=fake_predict):
            (Path(tmp)/'configs').mkdir()
            save(Path(tmp)/'configs/duplicate_groups.json',dict(groups=[]))
            inner=runner.execute(cfg,0,17,'inner','cpu')
            outer=runner.execute(inner['config'],0,29,'outer','cpu',selection=inner)
            self.assertEqual(inner['stage'],'inner'); self.assertEqual(outer['stage'],'outer')
            self.assertFalse(set(inner['split']['validation']) & set(outer['split']['test']))
            self.assertEqual(fitted.call_count,2)
            self.assertEqual(fitted.call_args.kwargs['fixed_epochs'],1)
            self.assertEqual(fitted.call_args.kwargs['lr_schedule'],[.001])
            runner.execute(inner['config'],0,29,'outer','cpu',selection=inner)
            self.assertEqual(fitted.call_count,2)

    def test_synthetic_report_marks_incomplete_protocol(self):
        cfg=configuration()
        counts=classification([0,1],[0,1],['S','F'])
        result=dict(status='completed',run_id='synthetic_unit_only',stage='outer',fold=0,seed=17,config=cfg,
                    evaluation=dict(metrics=counts,per_record={'1':counts}),decoder_scores=[])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'result.json'; save(path,result)
            output=build_report([path],Path(tmp)/'report',repeats=5,error_limit=0)
            summary=json.loads((output.parent/'tables/summary.json').read_text())
            self.assertFalse(next(iter(summary.values()))['complete_5_fold_protocol'])


if __name__=='__main__':
    unittest.main()
