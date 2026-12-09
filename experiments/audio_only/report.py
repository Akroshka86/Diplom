"""Aggregate actual saved runs, paired recording bootstrap, figures and Russian report."""
import csv,itertools,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import OUT,SIGN,PAUSE,save
from scoring import counts,summarize,inside,family

def main():
 results=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT/'predictions').glob('*.json'))]
 save(OUT/'metrics.json',results)
 records={r['id']:r for r in json.loads((OUT/'targets.json').read_text(encoding='utf-8'))}
 rows=[]; groups=defaultdict(list)
 for r in results:
  key=(r['architecture'],r['features'],r['context']); groups[key].append(r)
  for run in r['runs']:
   for tolerance,metrics in [('0.1',run['metrics']),*run['tolerance'].items()]:
    for h,task in enumerate(('sign','pause')):
     m=metrics[h]; rows.append(dict(architecture=key[0],features=key[1],context=key[2],fold=r['fold'],seed=run['seed'],tolerance=tolerance,task=task,
       macro_f1=m['macro_f1'],micro_f1=m['micro']['f1'],precision=m['micro']['precision'],recall=m['micro']['recall'],detection_f1=m['detection']['f1'],boundary_mae=m['boundary_mae'],
       parameters=run['parameters'],epochs=run['epochs'],training_seconds=run['training_seconds'],inference_seconds=run['inference_seconds'],model_bytes=run['model_bytes']))
 with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
 aggregates={}; count_arrays={}
 for key,rs in groups.items():
  perrecord={}; secondary=[[],[]]
  for r in rs:
   for i,n in enumerate(r['test']):
    perrecord[n]=np.mean([np.array(list(run['record_counts'][0][i]['table'].values())) for run in r['runs']],axis=0)
   for run in r['runs']:
    for pred in run['predictions']:
     n=pred['record']; rec=records[n]
     for mode in range(2):
      gold=rec['events'][0]; predicted=[e for e in pred['predicted'][0] if inside(e['time'],rec['coverage'][0])]
      if mode==1:
       gold=[e for e in gold if family(e['label']) in ('F','R','A')]; predicted=[e for e in predicted if family(e['label']) in ('F','R','A')]
       transform=lambda s:s[1]; labels=['none','L','M','H']
      else: transform=family; labels=['none']+sorted(set(family(s) for s in SIGN[1:]))
      item=counts([{**e,'label':transform(e['label'])} for e in gold],[{**e,'label':transform(e['label'])} for e in predicted],labels,.1)
      item['table']={c:(np.array(v)/len(r['runs'])).tolist() for c,v in item['table'].items()}
      item['detection']=(np.array(item['detection'])/len(r['runs'])).tolist()
      secondary[mode].append(item)
  count_arrays[key]=np.array([perrecord[n] for n in sorted(perrecord)])
  # Seed-averaged recording counts, one sampling unit per source recording.
  total=count_arrays[key].sum(0); tp,fp,fn,support=total.T
  f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=(2*tp+fp+fn)>0)
  fold_values=[np.mean([run['metrics'][0]['macro_f1'] for run in r['runs']]) for r in rs]
  aggregate=dict(architecture=key[0],features=key[1],context=key[2],macro_f1=float(f1[support>0].mean()),
       fold_mean=float(np.mean(fold_values)),fold_std=float(np.std(fold_values,ddof=1)),fold_values=fold_values,
       seed_fold_std=float(np.std([run['metrics'][0]['macro_f1'] for r in rs for run in r['runs']])),
       detection_f1=float(np.mean([run['metrics'][0]['detection']['f1'] for r in rs for run in r['runs']])),
       pause_f1=float(np.mean([run['metrics'][1]['micro']['f1'] for r in rs for run in r['runs']])),
       family=summarize(secondary[0]),register=summarize(secondary[1]),
       per_class={c:dict(f1=float(v) if s else None,support=float(s)) for c,v,s in zip(SIGN[1:],f1,support)})
  aggregates[key]=aggregate
 main_keys=[(m,'F4',1.) for m in ('M1','M2','M3','M4','M5')]
 rng=np.random.default_rng(2026); draw=rng.integers(0,46,(1000,46)); boot={}
 for key in aggregates:
  v=count_arrays[key][draw].sum(1); tp,fp,fn,support=v.transpose(2,0,1)
  f=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=(2*tp+fp+fn)>0)
  boot[key]=np.sum(f*(support>0),axis=1)/np.maximum(1,(support>0).sum(1))
  aggregates[key]['ci95']=np.quantile(boot[key],[.025,.975]).tolist()
 comparisons=[]
 for a,b in itertools.combinations(main_keys,2):
  d=boot[a]-boot[b]; comparisons.append(dict(a=a[0],b=b[0],delta=aggregates[a]['macro_f1']-aggregates[b]['macro_f1'],ci95=np.quantile(d,[.025,.975]).tolist()))
 save(OUT/'report_tables/summary.json',list(aggregates.values())); save(OUT/'report_tables/paired_bootstrap.json',comparisons)
 context_differences=[]
 for arch in ('M2','M3'):
  short=(arch,'F4',.3); long=(arch,'F4',3.)
  delta=boot[long]-boot[short]
  context_differences.append(dict(architecture=arch,contrast='3s minus 0.3s',delta=aggregates[long]['macro_f1']-aggregates[short]['macro_f1'],ci95=np.quantile(delta,[.025,.975]).tolist()))
 interaction=(boot[('M3','F4',3.)]-boot[('M3','F4',.3)])-(boot[('M2','F4',3.)]-boot[('M2','F4',.3)])
 save(OUT/'report_tables/context_bootstrap.json',dict(contrasts=context_differences,interaction_ci95=np.quantile(interaction,[.025,.975]).tolist()))
 best=max(main_keys,key=lambda k:aggregates[k]['macro_f1']); save(OUT/'configs/demo_selection.json',dict(architecture=best[0],features=best[1],context=best[2],basis='post-comparison full-corpus demonstration'))
 def table(keys):
  text='| Архитектура | Признаки | Контекст, с | Macro-F1 точного знака | Среднее по folds ± SD | F1 наличия, среднее | F1 степени паузы, среднее |\n|---|---|---:|---:|---:|---:|---:|\n'
  for k in keys:
   a=aggregates[k]; text+=f"| {k[0]} | {k[1]} | {k[2]:g} | {a['macro_f1']:.4f} | {a['fold_mean']:.4f} ± {a['fold_std']:.4f} | {a['detection_f1']:.4f} | {a['pause_f1']:.4f} |\n"
  return text
 ablation_arches=json.loads((OUT/'configs/ablation_selection.json').read_text(encoding='utf-8'))['selected']
 main_table=table(main_keys); ablation=table([k for k in aggregates if k[0] in ablation_arches and k[2]==1.]); context=table([k for k in aggregates if k[0] in ('M2','M3') and k[1]=='F4'])
 feature_differences=[]
 for arch in ablation_arches:
  for before,after in zip(('F1','F2','F3'),('F2','F3','F4')):
   a=(arch,before,1.); b=(arch,after,1.); delta=boot[b]-boot[a]
   feature_differences.append(dict(architecture=arch,before=before,after=after,delta=aggregates[b]['macro_f1']-aggregates[a]['macro_f1'],ci95=np.quantile(delta,[.025,.975]).tolist()))
 save(OUT/'report_tables/feature_bootstrap.json',feature_differences)
 for name,keys in [('features',[(a,f,1.) for a in ablation_arches for f in ('F1','F2','F3','F4')]),('context',[(a,'F4',c) for a in ('M2','M3') for c in (.3,1.,3.)])]:
  fig,ax=plt.subplots(figsize=(7,4))
  for arch in dict.fromkeys(k[0] for k in keys):
   kk=[k for k in keys if k[0]==arch]; xx=[k[1] if name=='features' else str(k[2]) for k in kk]
   ax.plot(xx,[aggregates[k]['macro_f1'] for k in kk],marker='o',label=arch)
  ax.set_ylabel('Exact sign macro-F1'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'figures/{name}.png',dpi=180); plt.close(fig)
 for name,t in [('architectures',main_table),('features',ablation),('context',context)]: (OUT/f'report_tables/{name}.md').write_text(t,encoding='utf-8')
 fig,ax=plt.subplots(figsize=(8,4)); vals=[aggregates[k]['macro_f1'] for k in main_keys]; intervals=np.array([aggregates[k]['ci95'] for k in main_keys])
 ax.bar([k[0] for k in main_keys],vals); ax.errorbar(range(5),vals,yerr=np.maximum(0,np.vstack([np.array(vals)-intervals[:,0],intervals[:,1]-np.array(vals)])),fmt='none',color='black',capsize=4)
 ax.set(ylabel='Exact sign macro-F1',title='Grouped out-of-fold audio-only comparison'); fig.tight_layout(); fig.savefig(OUT/'figures/architectures.png',dpi=180); plt.close(fig)
 errors=[]; conf=Counter()
 for r in groups[best]:
  run=r['runs'][0]
  for i,n in enumerate(r['test']):
   conf.update(run['record_counts'][0][i]['confusion'])
   errors.extend(dict(record=n,**e) for e in run['record_counts'][0][i]['errors'])
 labels=SIGN[1:]+['miss']; matrix=np.zeros((len(labels),len(labels)))
 for pair,value in conf.items():
  a,b=pair.split('|'); matrix[labels.index(a),labels.index(b)]+=value
 fig,ax=plt.subplots(figsize=(12,10)); ax.imshow(np.log1p(matrix)); ax.set_xticks(range(len(labels)),labels,rotation=90); ax.set_yticks(range(len(labels)),labels); ax.set(xlabel='Predicted',ylabel='Reference'); fig.tight_layout(); fig.savefig(OUT/'figures/confusion.png',dpi=180); plt.close(fig)
 chosen_errors=[]; seen_errors=set()
 for e in errors:
  pair=(e['gold']['label'] if e['gold'] else 'none',e['predicted']['label'] if e['predicted'] else 'miss')
  if pair not in seen_errors: chosen_errors.append(e); seen_errors.add(pair)
  if len(chosen_errors)==10: break
 error_text=[]
 for i,e in enumerate(chosen_errors,1):
  anchor=e['gold'] or e['predicted']; t=anchor['time']; n=e['record']; x=np.load(OUT/f'cache/{n}.npz')['acoustic']; times=np.arange(len(x))*.02; mask=(times>=t-1)&(times<=t+1)
  fig,axes=plt.subplots(2,1,figsize=(8,4),sharex=True); axes[0].plot(times[mask],np.where(x[mask,2]>0,2**x[mask,0],np.nan)); axes[1].plot(times[mask],x[mask,3]); axes[0].set_ylabel('F0, Hz'); axes[1].set_ylabel('log energy'); axes[1].set_xlabel('Time, s')
  for ax in axes:
   if e['gold']: ax.axvline(e['gold']['time'],color='green',label='Reference')
   if e['predicted']: ax.axvline(e['predicted']['time'],color='red',linestyle='--',label='Prediction')
  axes[0].legend(); fig.suptitle(f"Recording {n}: {e['gold']['label'] if e['gold'] else 'none'} / {e['predicted']['label'] if e['predicted'] else 'missing'}")
  fig.tight_layout(); fig.savefig(OUT/f'figures/error_{i:02}.png',dpi=160); plt.close(fig)
  error_text.append(f"{i}. Запись {n}, {t:.3f} с. Эталон {e['gold']['label'] if e['gold'] else 'нет события'}, прогноз {e['predicted']['label'] if e['predicted'] else 'пропуск'}. ![Ошибка {i}](figures/error_{i:02}.png)")
 save(OUT/'report_tables/errors.json',chosen_errors)
 audit=json.loads((OUT/'dataset_audit.json').read_text(encoding='utf-8'))
 architectures={'M1':'Random Forest, 80 деревьев, агрегаты скользящего окна','M2':'Две Conv1D по 32 канала, ядро 3, усреднение по времени','M3':'CNN и BiLSTM, по 24 состояния на направление','M4':'CNN и один Transformer Encoder, 4 головы, FFN 64, синусоидальное позиционное кодирование','M5':'Замороженный wav2vec 2.0 base, CNN-проекция и BiLSTM'}
 model_text='\n'.join(f"- {k}. {v}. Обучаемых параметров {groups[(k,'F4',1.)][0]['runs'][0]['parameters']}." for k,v in architectures.items())
 conclusion='Результаты требуют оценки доверительных интервалов сравнений M3/M4 с M1/M2. Наличие положительной разницы средних само по себе не подтверждает гипотезу.'
 supported=[]
 for p in comparisons:
  if p['a'] in ('M1','M2') and p['b'] in ('M3','M4') and p['ci95'][1]<0: supported.append(p)
 conclusion=('Гипотеза частично подтверждена в рамках внутреннего сравнения. Для части пар временных и базовых моделей интервал преимущества исключает ноль.' if supported else 'Гипотеза не получила убедительного подтверждения в этом протоколе. Это не доказывает отсутствие эффекта временного контекста в других условиях.')
 report=f'''# Сравнительный анализ архитектур нейронных сетей для автоматической просодической разметки англоязычной речи на основе акустических признаков

## 1. Цель, вопрос и гипотеза
Проверить, дают ли модели временных зависимостей преимущество в обнаружении и точной классификации просодических событий на малом английском корпусе. Гипотеза оценивалась по результатам, без предположения о её истинности.

## 2. Корпус
46 исходных записей, {audit['duration_seconds']/60:.2f} минуты. Разметка предоставлена пользователем и выполнена фонетистом. Использованы исходные JSONL, продолжения 13 диалогов и восстановленные позиции трёх лекций. Источники и SHA256 находятся в dataset_audit.json. Полные исходные тексты не передаются моделям. Идентификаторы исходных файлов задают группы. Личности дикторов неизвестны. Права на публикацию аудио, страниц учебных материалов и производной разметки требуют отдельного подтверждения правообладателями.

## 3. Подготовка и признаки
Гласные ядра ранее получены принудительным выравниванием, используются только для построения целевых времён. Событие знака задаётся центром ядра и целевым окном ±40 мс. Пауза задаётся концом предыдущего и началом следующего слова, при нулевом интервале целевое окно расширяется до ±40 мс. Это приближённые координаты, а не вручную измеренные акустические границы. MAE оценивает совпадение с таким эталоном.

Покрытие слоговой головы ограничено полностью сопоставленными словами, головы пауз — проверяемыми стыками. Остальные кадры имеют ignore index. Покрытие составляет {audit['covered_seconds'][0]/60:.2f} и {audit['covered_seconds'][1]/60:.2f} минуты соответственно. Полнота внутри сохранённых слов является допущением преобразования исходной транскрипции. Предсказания вычисляются по всему аудио, маска применяется только в loss и при оценке. Это оценка на частично покрытом корпусе.

F1 содержит log2 F0, его изменение и маску наличия F0. F2 добавляет log-энергию и изменение. F3 добавляет спектральный центроид и плоскостность. F4 добавляет 40 log-Mel каналов. Voicing-маска входит уже в F1 как обязательное указание отсутствующего F0. Шаг признаков 20 мс, шаг решений 40 мс. Praat использует автокорреляцию 50–800 Гц. Нормализация оценивается по покрытым обучающим кадрам. wav2vec обрабатывает десятисекундные блоки, его предобучение является отдельным фактором.

## 4. Архитектуры
{model_text}

```mermaid
flowchart LR
 A[Аудио] --> F[Акустические кадры]
 F --> R[Агрегаты окна → Random Forest]
 F --> C[Conv1D → Conv1D → усреднение]
 F --> L[Conv1D → Conv1D → BiLSTM → усреднение]
 F --> T[Conv1D → Conv1D → позиции → Transformer → усреднение]
 A --> W[wav2vec 2.0 → Conv1D → BiLSTM → усреднение]
 R --> H[Две головы → порог → временные события]
 C --> H
 L --> H
 T --> H
 W --> H
```

Все модели имеют две независимые головы. CNN извлекает локальные признаки и усредняет их по окну. BiLSTM обрабатывает последовательность в обоих направлениях. Transformer использует внимание и позиции. M5 включает предварительное акустическое обучение на внешних данных, поэтому его преимущество нельзя приписывать только рекуррентной архитектуре.

## 5. Протокол
Пять внешних GroupKFold по исходным файлам. Внутри каждого — одно фиксированное групповое train/validation разделение. Одна заранее заданная компактная конфигурация на архитектуру, подбор порогов 0.35/0.5/0.65 и ранняя остановка на внутренней проверке. Для нейросетей три seed 17/29/43. До 12 эпох, patience 3, AdamW, lr .003, weight decay .001, dropout .2, clipping 1. До 6000 случайных покрытых окон на эпоху. Итоговое число эпох переносится из внутренней проверки. CPU, mixed precision не применялся. Параметры, время и размер каждого обученного экземпляра находятся в metrics.csv.

Декодирование объединяет соседние активные решения одного класса. Позиция знака — максимум уверенности, границы паузы — края объединённого интервала. Confidence является выходом softmax/лесного классификатора и не калиброван. Для оценки применяется взаимно-однозначное сопоставление по времени без использования класса, с максимальным числом допустимых пар и минимальной суммарной дистанцией. Ошибочный класс даёт FP и FN. Допуски 50/100/200 мс. Основная метрика — event-level macro-F1 точных знаков по классам с положительным support; отсутствующие классы отражены как null. Регистр дополнительно оценивается на событиях с регистрами L/M/H.

Предыдущие эксперименты проекта повлияли на выбор методов. Это внутренняя воспроизводимая сравнительная проверка, без нового blind test и без утверждения о speaker-independent оценке.

## 6. Пять архитектур
{main_table}

95%-е интервалы основной метрики находятся в report_tables/summary.json. Парные интервалы разностей рассчитаны по 1000 повторных выборок исходных записей. Seed усредняются внутри записи и не считаются независимыми объектами. Классы, отсутствующие в конкретной bootstrap-выборке, имеют неопределённую метрику. Интервалы описательные, поправка на множественные сравнения не применялась.

## 7. Абляции признаков
Две архитектуры выбраны по средним внутренним проверкам, без использования внешних тестовых метрик для этого решения.
{ablation}

![Абляция признаков](figures/features.png)

Парные изменения при добавлении энергии, расширенных характеристик и log-Mel с интервалами приведены в feature_bootstrap.json. Достаточность F0 оценивается относительно F4 на этих данных, без универсального вывода о всех корпусах.

## 8. Временной контекст
Размеры 0.3/1/3 секунды меняются при фиксированной архитектуре и остальных настройках. CNN с усреднением тоже получает доступ к полному окну, хотя локальные свёртки имеют ограниченное рецептивное поле.
{context}

![Контекст](figures/context.png)

В context_bootstrap.json приведены изменения от 0.3 до 3 секунд для обеих архитектур и интервал взаимодействия: изменение BiLSTM минус изменение CNN.

## 9. Ошибки и редкие классы
Матрица ошибок и примеры ниже относятся к первому seed каждой внешней группы выбранной модели. Редкие классы остаются исходными. Дополнительная оценка семейств и регистра находится в summary.json. На единичных метках оценки нестабильны.

![Матрица ошибок](figures/confusion.png)

{chr(10).join(error_text)}

## 10. Обсуждение
Лучшая основная конфигурация по pooled macro-F1 — {best[0]} ({aggregates[best]['macro_f1']:.4f}). Рейтинг зависит от целевой метрики. F1 наличия и степени паузы приведены отдельно. Разности между архитектурами нельзя интерпретировать как причинно доказанные механизмы. Для M5 одновременно меняются представление и наличие предобучения. Истории train/validation loss сохранены для анализа переобучения. Верхняя граница 12 эпох ограничивает выводы о потенциале архитектур.

## 11. Проверка гипотезы
{conclusion}
Численные попарные разности и интервалы находятся в paired_bootstrap.json. Эксперимент с контекстом следует интерпретировать совместно с этими сравнениями.

## 12. Ограничения
Малый корпус, редкие метки, неизвестные дикторы, приближённые времена, частичное покрытие, один внутренний split, ограниченный бюджет обучения, отсутствие независимой внешней проверки. Поиск дубликатов включает хеши декодированного аудио и скользящие спектральные отпечатки, но не гарантирует обнаружения любых преобразованных копий. Модели могут использовать свойства записи. Повторный отбор по результатам внешней CV создаёт оптимизм при выборе демонстрационной модели.

## 13. Дальнейшая ВКР
Использовать {best[0]} как кандидата для дальнейшей независимой проверки. Приоритет — экспертная разметка непрерывных интервалов и ручных временных координат, новые записи и более устойчивые оценки редких классов. Частичная разморозка wav2vec и комбинация с явным F0 остаются дополнительными экспериментами.

## 14. Формулировки для статьи
Цель исследования — сравнительная оценка компактных архитектур audio-only детектирования просодических событий английской речи. Задачи включали аудит корпуса, формирование временных меток, групповую кросс-валидацию пяти моделей, абляции признаков и контекста, анализ ошибок и неопределённости. Практический вклад — единый воспроизводимый протокол, исходные прогнозы и независимый от текста интерфейс вывода событий. Внутренние результаты приведены в таблицах разделов 6–8. Новизну относительно всей литературы настоящее исследование отдельно не устанавливает. Заключение — {conclusion.lower()}

## Проверяемые источники
- Breiman, Random Forests, 2001. https://doi.org/10.1023/A:1010933404324
- Hochreiter, Schmidhuber, Long Short-Term Memory, 1997. https://doi.org/10.1162/neco.1997.9.8.1735
- Vaswani et al., Attention Is All You Need, 2017. https://arxiv.org/abs/1706.03762
- Baevski et al., wav2vec 2.0, 2020. https://arxiv.org/abs/2006.11477
- Praat, pitch analysis. https://praat.org/manual/pitch_analysis_by_raw_autocorrelation.html
'''
 (OUT/'report.md').write_text(report,encoding='utf-8')
 print('report ready',len(rows),'metric rows',best,flush=True)

if __name__=='__main__': main()
