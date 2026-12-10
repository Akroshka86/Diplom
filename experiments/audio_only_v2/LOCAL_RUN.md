# Локальный запуск v2 в PowerShell

Все команды выполняются из `D:\Diplom`. Окружение `.venv-gpu` создаётся по [LOCAL_GPU_SETUP.md](../../LOCAL_GPU_SETUP.md). В этом этапе разработки команды обучения **не выполнялись**.

## 1. Безопасные проверки

```powershell
Set-Location D:\Diplom
.\experiments\audio_only_v2\scripts\Check_GPU.ps1
.\experiments\audio_only_v2\scripts\Diagnose.ps1 -Metadata
```

`Diagnose` проверяет синтаксис и небольшие CPU-тесты на искусственных данных; `-Metadata` читает только существующую разметку и координаты. Он не читает аудио, не строит признаки, не загружает энкодер, не обучает модели. Для проверки кода в старом окружении можно явно указать `-Python .venv/Scripts/python.exe` (это не проверка CUDA).

Все Python CLI ниже можно вызвать с `--help`. Для каждого исследования сначала получите план **без `-Execute`**. Полная декартова сетка параметров не запускается ни одной командой.

## 2. Первый диагностический запуск — уже обучение

Следующая команда выполнит overfit-test на 150 окнах и одно внутреннее oracle-обучение M3/fold 0:

```powershell
.\experiments\audio_only_v2\scripts\Quick_Diagnostic.ps1 -Execute
```

Отдельный overfit-test (50 эпох, без регуляризации по умолчанию; метрика измеряется на той же подвыборке):

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.overfit_test --fold 0 --architecture M3 --mode oracle --size 150 --device cuda --require-cuda --amp
```

Перед большими сериями проверьте `epochs.jsonl`, `window_counts.json` и результаты этого теста. Неспособность запомнить маленькую выборку — диагностический сигнал, а не автоматическое доказательство ошибки архитектуры. Не переносите качество запоминания в научную таблицу обобщения.

## 3. Oracle для четырёх архитектур

```powershell
# Только показать план:
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study oracle -Amp
# Внутренние диагностические обучения, когда вы решите их начать:
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study oracle -Amp -Execute -Resume
```

Без `-Folds` используются 0–4; для предварительной проверки укажите `-Folds 0`. M1 автоматически остаётся на CPU. Для внешней оценки всех заранее объявленных oracle-вариантов:

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study oracle -Stage outer -AllCandidates -Execute -Resume
```

Это отдельный рейтинг D1, не audio-only event detection. Позднее oracle можно повторить с параметрами, выбранными для D2, передав соответствующий `-SelectionIndex`; тогда сравнение D1/D2 будет лучше контролировать контекст и параметры.

## 4. Pooling → контекст → обучение

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study pooling -Amp -Execute -Resume

.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.select --mode detection --experiments pooling --architectures M2 M3 M4 --output experiments/audio_only_v2/selections/pooling.json

.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study context -SelectionIndex experiments/audio_only_v2/selections/pooling.json -Amp -Execute -Resume

.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.select --mode detection --experiments context --architectures M2 M3 M4 --output experiments/audio_only_v2/selections/context.json

.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study training -SelectionIndex experiments/audio_only_v2/selections/context.json -Amp -Execute -Resume
```

При подборе используется только seed 17. Выбор производится отдельно для каждого внешнего fold и каждой архитектуры, только по её внутренней валидации. Файл selection проверяет хеш выбранного результата. По умолчанию требуются все пять folds; `--allow-partial` предназначен только для локального пилота, а не полного итогового сравнения.

Добавьте RF baseline в задаче обнаружения и выберите конфигурации четырёх архитектур:

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study final -Architectures M1 -Execute -Resume
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.select --mode detection --experiments training final --architectures M1 M2 M3 M4 --output experiments/audio_only_v2/selections/training.json
```

Если нужны контролируемые внешние результаты **каждого** mean/center/attention, а не только выбора лучшего, выполните отдельную серию:

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study pooling -Stage outer -AllCandidates -Execute -Resume
```

Аналогично можно указать `-Study context`. Эти серии дороже; они не включены автоматически в финальный запуск. `-AllCandidates` оценивает только уже завершённые внутренние варианты. Не добавляйте новые варианты по внешним результатам и не выдавайте их за заранее выбранные.

## 5. Проверка декодирования без переобучения

Для одного выбранного внутреннего результата:

```powershell
$choices = Get-Content experiments/audio_only_v2/selections/training.json -Raw | ConvertFrom-Json
$innerResult = $choices.by_fold.'0'.M3.selected_result
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.redecode --result $innerResult
```

Команда читает сохранённые вероятности validation, выбирает декодер и сохраняет новый результат. `redecode` отвергает outer-результаты как источник настройки. Для применения к выбранным моделям всех folds без повторного обучения:

```powershell
foreach ($foldChoice in $choices.by_fold.PSObject.Properties) {
    foreach ($modelChoice in $foldChoice.Value.PSObject.Properties) {
        .\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.redecode --result $modelChoice.Value.selected_result
        if ($LASTEXITCODE -ne 0) { throw 'Decoder selection failed' }
    }
}
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.select --mode detection --experiments decoding --architectures M1 M2 M3 M4 --output experiments/audio_only_v2/selections/decoding.json
```

После появления outer-вероятностей можно оценить отдельные семейства декодеров без переобучения. Замените пути на реальные результаты того же fold и той же конфигурации:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.redecode_outer --outer-result experiments/audio_only_v2/results/OUTER_RUN/result.json --inner-result experiments/audio_only_v2/results/INNER_DECODING_RUN/result.json
```

Для каждого семейства выбирается лучший вариант **из inner**, после чего он применяется к неизменённому outer. Внешние метрики не выбирают победителя для обучения. Для парных итоговых интервалов повторите такую оценку на всех folds/seeds соответствующей серии.

## 6. Итоговая внешняя оценка

```powershell
# План выбранных моделей; ещё без обучения:
.\experiments\audio_only_v2\scripts\Full_Experiment.ps1 -SelectionIndex experiments/audio_only_v2/selections/decoding.json
# Внешний refit и оценка: 5 folds, 3 seed у нейросетей, 1 seed у RF:
.\experiments\audio_only_v2\scripts\Full_Experiment.ps1 -SelectionIndex experiments/audio_only_v2/selections/decoding.json -Execute -Resume
```

Эта команда не обучает M5, если он не был отдельно включён в selection. Все параметры, AMP, эпохи, LR schedule и декодер наследуются из inner; подстройки по внешним метрикам нет. Результаты разных folds могут иметь разные выбранные настройки — это сравнение процедур подбора. Для чистого эффекта архитектуры используйте сопоставимые фиксированные конфигурации.

## 7. Двухэтапный подход и вторичные эксперименты

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study two_stage -SelectionIndex experiments/audio_only_v2/selections/training.json -Architectures M2 M3 M4 -Amp -Execute -Resume
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.select --mode two_stage --experiments two_stage --architectures M2 M3 M4 --output experiments/audio_only_v2/selections/two_stage.json
.\experiments\audio_only_v2\scripts\Full_Experiment.ps1 -SelectionIndex experiments/audio_only_v2/selections/two_stage.json -Execute -Resume
```

Серия `two_stage` готовит обе версии (`detection`, `two_stage`) при одинаковых остальных параметрах. Для строго парного сравнения также выберите `--mode detection --experiments two_stage` в отдельный selection и выполните его outer-серию.

F1–F4 вторичны. Выберите архитектуры по внутренним результатам, не по внешнему рейтингу, и передайте их явно; ниже M3/M4 — пример выбора, а не утверждение об их превосходстве:

```powershell
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study features -SelectionIndex experiments/audio_only_v2/selections/training.json -Architectures M3 M4 -Amp -Execute -Resume
# Отдельный дополнительный pretrained-фактор:
.\experiments\audio_only_v2\scripts\Run_Study.ps1 -Study wav2vec -Architectures M5 -Amp -Execute -Resume
```

Для features/wav2vec затем создайте свои inner selection и выполните их outer-серию, либо оцените все заранее определённые варианты через `-AllCandidates`. M5 требует существующего полного wav2vec-кэша; автоматически он не создаётся и веса не скачиваются.

## 8. Один запуск и возобновление

Один внутренний запуск с явными параметрами:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.run --experiment pooling --architecture M3 --features F4 --context 0.3 --pooling center --mode detection --fold 0 --seed 17 --device cuda --require-cuda --amp --resume
```

Для собственного JSON, например с меньшим batch size, используйте `--config experiments/audio_only_v2/configs/my_config.json`. Все параметры конфигурации входят в ID. Изменение batch size/AMP/кода — новая серия, не продолжение старой. В `.json` можно задать `balance: "sampler"`, dropout, weight decay и scheduler. На GPU с 6 ГБ начните с batch size 32; это не гарантия достаточности памяти для любого окна/M5.

Возобновить ту же внутреннюю серию:

```powershell
.\experiments\audio_only_v2\scripts\Resume.ps1 -Study training -SelectionIndex experiments/audio_only_v2/selections/context.json -Amp -Execute
```

Возобновить итоговую серию:

```powershell
.\experiments\audio_only_v2\scripts\Full_Experiment.ps1 -SelectionIndex experiments/audio_only_v2/selections/decoding.json -Execute -Resume
```

Сохраните прежние флаги, selection и код. Завершённые результаты пропускаются, остальные восстанавливаются по последней сохранённой эпохе. `progress.json` содержит состояние; истинным признаком завершения служит атомарный `result.json`. После аварийного завершения процесса статус может остаться running до следующего resume, но checkpoint сохраняется отдельно.

## 9. Отчёт и инференс

```powershell
.\experiments\audio_only_v2\scripts\Report.ps1
```

Отчёт будет в `experiments/audio_only_v2/reports/<fingerprint>/report.md`, таблицы — в `tables/`, графики — в `figures/`. По умолчанию 1000 bootstrap-повторов и до 10 графиков ошибок. Отсутствующие результаты остаются отсутствующими, неполные серии явно помечаются. Oracle/overfit не смешиваются с event-level рейтингом.

Для рабочего аудио используйте **detection/two_stage** pipeline из `checkpoints/<run_id>/pipeline.joblib`:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.audio_only_v2.infer recording.wav --pipeline experiments/audio_only_v2/checkpoints/RUN_ID/pipeline.joblib --device cuda --require-cuda --output events_v2.json
```

CLI получает только аудио и обученный pipeline. Oracle pipeline для полноценного обнаружения отвергается. Модель внешнего fold обучена только на его train-записях, поэтому это не автоматически итоговая модель на всём корпусе. Обучение демонстрационной модели на всех записях не входит в эту подготовку.
