"""Build a report only from completed v2 artifacts; never train or tune on test."""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import HERE, OLD, read, save, digest, file_hash
from .metrics import aggregate_event, aggregate_oracle, paired_bootstrap


def metric(result):
    if result['stage'] == 'overfit':
        return result['evaluation']
    value = result['evaluation']['metrics']
    return value if result['config']['mode'] == 'oracle' else value['0.1']


def method_key(result):
    cfg = result['config']
    return digest([result.get('cohort') or cfg, cfg['architecture'], cfg['mode']])[:12]


def record_averages(results):
    by_record = defaultdict(dict)
    for result in results:
        items = result['evaluation']['per_record']
        if result['config']['mode'] != 'oracle':
            items = items['0.1']
        for n, value in items.items():
            if result['seed'] in by_record[n]:
                raise ValueError('Duplicate record/seed within one report method; choose distinct cohorts')
            by_record[n][result['seed']] = value
    oracle = results[0]['config']['mode'] == 'oracle'
    averaged = {}
    for n, seeds in by_record.items():
        values = list(seeds.values())
        item = dict(confusion_matrix=np.mean([v['confusion_matrix'] for v in values], axis=0).tolist())
        if not oracle:
            item.update(table={c: np.mean([v['table'][c] for v in values], axis=0).tolist() for c in ('S', 'F')},
                        detection=np.mean([v['detection'] for v in values], axis=0).tolist(),
                        localization_errors=[e for v in values for e in v['localization_errors']])
        averaged[n] = item
    return averaged, {n: sorted(s) for n, s in by_record.items()}


def summarize_method(results):
    averaged, seeds = record_averages(results)
    oracle = results[0]['config']['mode'] == 'oracle'
    summary = (aggregate_oracle if oracle else aggregate_event)(list(averaged.values()))
    folds, seed_means = defaultdict(list), defaultdict(list)
    for r in results:
        score = metric(r)['macro_f1']
        if score is not None:
            folds[r['fold']].append(score)
            seed_means[r['seed']].append(score)
    fold_means = [float(np.mean(v)) for v in folds.values()]
    s = [float(np.mean(v)) for v in seed_means.values()]
    expected_seeds = [17] if results[0]['config']['architecture'] == 'M1' else [17, 29, 43]
    complete = set(folds) == set(range(5)) and all(v == expected_seeds for v in seeds.values())
    return dict(pooled=summary, fold_mean=float(np.mean(fold_means)) if fold_means else None,
                fold_sd=float(np.std(fold_means, ddof=1)) if len(fold_means)>1 else None,
                seed_mean_sd=float(np.std(s, ddof=1)) if len(s)>1 else None,
                folds=sorted(folds), seeds=sorted(seed_means), complete_5_fold_protocol=complete), averaged, seeds


def write_csv(path, rows):
    if not rows:
        path.write_text('status\nno_completed_results\n', encoding='utf-8-sig')
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=columns)
        out.writeheader(); out.writerows(rows)


def controlled_architecture(left, right):
    if {left[0]['config']['architecture'], right[0]['config']['architecture']} not in ({'M2','M3'}, {'M2','M4'}):
        return False
    def configs(rows):
        out = {}
        for r in rows:
            cfg = {k:v for k,v in r['config'].items() if k not in ('architecture','experiment')}
            out[r['fold']] = cfg
        return out
    return configs(left) == configs(right)


def build_report(paths, destination, repeats=1000, error_limit=10):
    results = [read(p) for p in paths]
    results = [r for r in results if r.get('status') == 'completed']
    manifest = dict(inputs={str(p):file_hash(p) for p in paths}, bootstrap_repeats=repeats, error_limit=error_limit,
                    generator_sha256=file_hash(__file__))
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        if (destination/'manifest.json').exists() and read(destination/'manifest.json') == manifest:
            return destination/'report.md'
        raise FileExistsError('Report destination contains other results; choose a new directory')
    destination.mkdir(parents=True, exist_ok=True)
    tables, figures = destination/'tables', destination/'figures'
    tables.mkdir(); figures.mkdir()
    rows_by_mode = defaultdict(list)
    groups = defaultdict(list)
    for r in results:
        m, cfg = metric(r), r['config']
        row = dict(run=r['run_id'], stage=r['stage'], experiment=cfg['experiment'], mode=cfg['mode'],
                   architecture=cfg['architecture'], features=cfg['features'], context=cfg['context'], pooling=cfg['pooling'],
                   lr=cfg['lr'], dropout=cfg['dropout'], weight_decay=cfg['weight_decay'], balance=cfg['balance'],
                   fold=r['fold'], seed=r['seed'], macro_f1=m['macro_f1'],
                   f1_S=m['per_class'].get('S',{}).get('f1'), f1_F=m['per_class'].get('F',{}).get('f1'),
                   support_S=m['per_class'].get('S',{}).get('support'), support_F=m['per_class'].get('F',{}).get('support'),
                   accuracy=m.get('accuracy'), balanced_accuracy=m.get('balanced_accuracy'),
                   event_f1=m.get('detection',{}).get('f1'), localization_mae=m.get('localization_mae'))
        rows_by_mode[r['stage']+'_'+cfg['mode']].append(row)
        if r['stage'] == 'outer':
            groups[method_key(r)].append(r)
    for mode, rows in rows_by_mode.items():
        write_csv(tables/(mode+'.csv'), rows)
    summaries, averaged, seed_sets, comparison = {}, {}, {}, []
    for key, group in groups.items():
        summary, averaged[key], seed_sets[key] = summarize_method(group)
        summaries[key] = dict(summary, architecture=group[0]['config']['architecture'], mode=group[0]['config']['mode'],
                              cohort=group[0].get('cohort'), configurations=[r['config'] for r in group])
    for a, b in itertools.combinations(sorted(groups), 2):
        left, right = groups[a], groups[b]
        mode = 'oracle' if left[0]['config']['mode'] == 'oracle' else 'detection'
        if (right[0]['config']['mode'] == 'oracle') != (mode == 'oracle'):
            continue
        reason = None
        if not summaries[a]['complete_5_fold_protocol'] or not summaries[b]['complete_5_fold_protocol']:
            reason = 'Incomplete five-fold/seed protocol'
        elif set(averaged[a]) != set(averaged[b]):
            reason = 'Different evaluated recordings'
        elif {r.get('annotation_fingerprint') for r in left} != {r.get('annotation_fingerprint') for r in right}:
            reason = 'Different annotation provenance'
        elif {digest([r['config'].get('class_mapping'),r['config']['target_radius']]) for r in left} != {digest([r['config'].get('class_mapping'),r['config']['target_radius']]) for r in right}:
            reason = 'Different target mapping or temporal evaluation mask'
        elif left[0]['config']['architecture'] != 'M1' and right[0]['config']['architecture'] != 'M1' and seed_sets[a] != seed_sets[b]:
            reason = 'Different seed sets'
        elif {r['fold']:r['split']['test'] for r in left} != {r['fold']:r['split']['test'] for r in right}:
            reason = 'Different outer splits'
        if reason:
            comparison.append(dict(left=a, right=b, mode=mode, not_computed=reason)); continue
        group_map = left[0]['split']['groups']
        stats = paired_bootstrap(averaged[a], averaged[b], mode, repeats, groups=group_map)
        comparison.append(dict(left=a, right=b, mode=mode, **stats, controlled_architecture=controlled_architecture(left,right)))
    save(tables/'summary.json', summaries)
    save(tables/'paired_bootstrap.json', comparison)
    errors = []
    for r in results:
        if r['stage'] != 'outer' or r['config']['mode'] == 'oracle':
            continue
        for number, item in r['evaluation']['per_record']['0.1'].items():
            for error in item['errors']:
                errors.append(dict(run=r['run_id'], record=int(number), **error))
    save(tables/'errors.json', errors)
    # Independent descriptive panels. Oracle and detection never share a ranking.
    if summaries:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for mode in ('oracle','detection','two_stage'):
            keys = [k for k,s in summaries.items() if s['mode']==mode]
            if not keys:
                continue
            fig, ax = plt.subplots(figsize=(max(6,len(keys)*.65),4))
            ax.bar(range(len(keys)), [summaries[k]['pooled']['macro_f1'] if summaries[k]['pooled']['macro_f1'] is not None else np.nan for k in keys])
            ax.set_xticks(range(len(keys)), [summaries[k]['architecture']+' / '+k[:6] for k in keys], rotation=30)
            ax.set_ylabel('Macro-F1'); ax.set_ylim(0,1); fig.tight_layout()
            fig.savefig(figures/f'architectures_{mode}.png', dpi=160); plt.close(fig)
        for key, summary in summaries.items():
            cm=np.asarray(summary['pooled']['confusion_matrix']); labels=['S','F'] if summary['mode']=='oracle' else ['S','F','miss']
            fig,ax=plt.subplots(figsize=(4,4)); ax.imshow(cm,cmap='Blues')
            ax.set_xticks(range(len(labels)),labels); ax.set_yticks(range(len(labels)),labels)
            ax.set_xlabel('Predicted'); ax.set_ylabel('Reference')
            for i,j in np.ndindex(cm.shape): ax.text(j,i,f'{cm[i,j]:.1f}',ha='center',va='center')
            fig.tight_layout(); fig.savefig(figures/f'confusion_{key}.png',dpi=160); plt.close(fig)
        for i,error in enumerate(errors[:error_limit]):
            path=OLD/f"cache/{error['record']}.npz"
            if not path.exists(): continue
            with np.load(path) as cache: x=cache['acoustic']
            center=(error['gold'] or error['predicted'])['time']; t=np.arange(len(x))*.02
            mask=(t>=center-1)&(t<=center+1)
            f0=np.where(x[:,2]>.5,2**x[:,0],np.nan)
            fig,axes=plt.subplots(2,1,figsize=(8,4),sharex=True)
            axes[0].plot(t[mask],f0[mask]); axes[1].plot(t[mask],x[mask,3])
            axes[0].set_ylabel('F0, Hz'); axes[1].set_ylabel('log energy'); axes[1].set_xlabel('seconds')
            for name,color in [('gold','green'),('predicted','red')]:
                if error[name]:
                    for ax in axes: ax.axvline(error[name]['time'],color=color,label=name+': '+error[name]['label'])
            axes[0].legend(); fig.suptitle(f"record {error['record']}; {error['run']}",fontsize=7)
            fig.tight_layout(); fig.savefig(figures/f'error_{i+1:02}.png',dpi=160); plt.close(fig)
    # Learning curves remain useful before there are outer results. Read logs only.
    if results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for r in results:
            parent=HERE/'checkpoints'/r['run_id']
            for log in parent.glob('*/epochs.jsonl'):
                import json
                history=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
                if not history: continue
                fig,axes=plt.subplots(1,2,figsize=(9,3))
                axes[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],label='train weighted loss')
                validation=[h for h in history if h.get('validation_loss') is not None]
                if validation:
                    axes[0].plot([h['epoch'] for h in validation],[h['validation_loss'] for h in validation],label='validation unweighted NLL')
                    axes[1].plot([h['epoch'] for h in validation],[h['validation']['macro_f1'] for h in validation],label='validation macro-F1')
                axes[0].legend(); axes[1].set_ylim(0,1)
                fig.tight_layout(); fig.savefig(figures/f'learning_{r["run_id"]}_{log.parent.name}.png',dpi=120); plt.close(fig)
        for category,field in [('pooling','pooling'),('context','context'),('training','lr'),('features','features')]:
            for mode in ('oracle','detection','two_stage'):
                subset=[row for values in rows_by_mode.values() for row in values if row['experiment']==category and row['mode']==mode]
                for stage in ('inner','outer'):
                    values=[row for row in subset if row['stage']==stage and row['macro_f1'] is not None]
                    if not values: continue
                    buckets=defaultdict(list)
                    for row in values: buckets[(row['architecture'],str(row[field]))].append(row['macro_f1'])
                    keys=sorted(buckets); fig,ax=plt.subplots(figsize=(max(6,len(keys)*.7),3.5))
                    ax.bar(range(len(keys)),[np.mean(buckets[k]) for k in keys])
                    ax.set_xticks(range(len(keys)),[' / '.join(k) for k in keys],rotation=35)
                    ax.set_ylabel('Macro-F1'); ax.set_ylim(0,1); fig.tight_layout()
                    fig.savefig(figures/f'{category}_{stage}_{mode}.png',dpi=140); plt.close(fig)
    write_csv(tables/'architecture_summary.csv',[dict(method=k,architecture=s['architecture'],mode=s['mode'],
        macro_f1=s['pooled']['macro_f1'],fold_mean=s['fold_mean'],fold_sd=s['fold_sd'],seed_mean_sd=s['seed_mean_sd'],
        complete_protocol=s['complete_5_fold_protocol'],f1_S=s['pooled']['per_class']['S']['f1'],
        f1_F=s['pooled']['per_class']['F']['f1']) for k,s in summaries.items()])
    hypothesis='Не проверена: нет полного сопоставимого внешнего сравнения.'
    controlled=[p for p in comparison if p.get('controlled_architecture') and p.get('ci95') and p['mode']=='detection']
    if controlled:
        intervals=[]
        for p in controlled:
            sign=1 if summaries[p['left']]['architecture'] in ('M3','M4') else -1
            intervals.append(sorted(sign*x for x in p['ci95']))
        if all(lo>0 for lo,hi in intervals): hypothesis='Получена поддержка гипотезы в сопоставимых внутренних групповых проверках; это не независимое внешнее подтверждение.'
        elif all(hi<0 for lo,hi in intervals): hypothesis='Сопоставимые результаты противоречат преимуществу временных архитектур.'
        else: hypothesis='Однозначная поддержка не установлена: интервалы или сравнения дают неоднородный результат.'
    sections = [
      '# Диагностическое исследование S/F — audio_only_v2',
      f'Завершённых артефактов: {len(results)}. Внешних запусков: {sum(r["stage"]=="outer" for r in results)}. Числа отражают только сохранённые результаты.',
      '## 1. Сравнение архитектур\nТаблицы раздельно по inner/outer и oracle/detection/two_stage. Сводка: [summary.json](tables/summary.json). Незавершённые протоколы помечены; результаты inner не являются внешней оценкой.',
      '## 2. S и F отдельно\nF1, support и матрицы ошибок находятся в таблицах. Отсутствующий support обозначается null; основной Macro-F1 усредняется только по поддержанным классам.',
      '## 3. Pooling\nСравнивайте mean, center и attention при одинаковых остальных настройках. mean смешивает позиции, но его вред нельзя считать заранее доказанным.',
      '## 4. Размер контекста\nДля center-CNN рецептивное поле двух свёрток — 5 кадров, поэтому добавочные далёкие кадры сами по себе недоступны центральному выходу. BiLSTM и Transformer имеют доступ к соседям.',
      '## 5. Обучение\nСопоставляйте lr, best_epoch, dropout, балансировку и кривые epochs.jsonl. Overfit — запоминание своей выборки, не оценка обобщения.',
      '## 6. Oracle и полное обнаружение\nD1 использует эталонные позиции только для диагностики; его Accuracy/Macro-F1 нельзя ранжировать вместе с event-F1 D2.',
      '## 7. Декодирование\nПараметры выбраны только на внутренней валидации. Полные исходные вероятности сохранены. decoder_scores в результатах inner показывают проверенные варианты, а не внешний выигрыш.',
      '## 8. Одноэтапная и двухэтапная системы\nВо втором этапе D2 используются позиции детектора. Сравнение требует одинаковых folds, покрытия и seed.',
      f'## 9. Ошибки\nСохранено {len(errors)} ошибок обнаружения/классификации: [errors.json](tables/errors.json). До {error_limit} доступных примеров имеют графики F0/энергии в figures/.',
      '## 10. Проверка гипотезы\n'+hypothesis+' Парные 95%-е интервалы: [paired_bootstrap.json](tables/paired_bootstrap.json). Bootstrap по исходным записям/группам, seed усредняются внутри записи. Поправка на множественные сравнения не применялась; интервалы описательные.',
      '## 11. Ограничения и рекомендации\n46 ранее исследованных записей; это не blind test и не speaker-independent проверка. Времена — производные выравнивания. Оценка D2 маскируется только известными интервалами; полноту обнаружения на неразмеченной речи она не устанавливает. NONE взят из явных исходных none-ядер, а не из пробелов в разметке. Предобучение M5 — отдельный фактор. Выбирайте параметры по inner; новые утверждения о качестве допустимы только после завершения протокола.']
    if not results:
        sections.insert(2,'Эксперименты ещё не выполнены. Метрики и выводы об улучшении отсутствуют.')
    for category, field in [('pooling','pooling'),('context','context'),('training','lr'),('features','features'),('two_stage','mode')]:
        rows=[row for values in rows_by_mode.values() for row in values if row['experiment']==category]
        write_csv(tables/f'comparison_{category}.csv',rows)
    decoder_rows=[]
    for r in results:
        for candidate in r.get('decoder_scores',[]):
            decoder_rows.append(dict(run=r['run_id'],stage=r['stage'],mode=r['config']['mode'],**candidate['settings'],macro_f1=candidate['metrics']['macro_f1']))
    write_csv(tables/'comparison_decoding.csv',decoder_rows)
    (destination/'report.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    save(destination/'manifest.json',manifest)
    return destination/'report.md'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--error-plots',type=int,default=10)
    args=p.parse_args()
    if args.bootstrap<1 or args.error_plots<0: p.error('Invalid report settings')
    paths=sorted((HERE/'results').glob('*/result.json'))
    identifier=digest([(str(p),file_hash(p)) for p in paths]+[args.bootstrap,args.error_plots,file_hash(__file__)])[:12]
    print(build_report(paths,args.output_dir or HERE/'reports'/identifier,args.bootstrap,args.error_plots))


if __name__=='__main__':
    main()
