# Полная последовательность команд audio_only_v2

Откройте **PowerShell 7.3+ (`pwsh`)**. Выполняйте блоки по порядку, переходя к следующему только после успешного завершения предыдущего. Обучающие команды ниже подготовлены для вашего запуска; при составлении инструкции они не выполнялись.

Исходные данные и готовые кэши должны оставаться в `D:\Diplom`. Их исключение из Git не удаляет локальные файлы. Для другого компьютера см. [GIT_FILES.md](GIT_FILES.md). Во время серии не меняйте Python-код, словарь, декодеры, версии библиотек и исходные данные: они входят в fingerprint. Все выборы параметров выполняются на inner; внешние метрики не используются для выбора.

## 0. Консоль и окружение

```powershell
Set-Location D:\Diplom
if ($PSVersionTable.PSVersion -lt [version]'7.3') { throw 'Откройте PowerShell 7.3+ командой pwsh' }
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$V2 = 'experiments/audio_only_v2'
$Py = '.\.venv-gpu\Scripts\python.exe'
```

Если `.venv-gpu` ещё не создано, выполните установку **один раз**:

```powershell
py -3.11 -m venv .venv-gpu
& $Py -m pip install --upgrade pip
& $Py -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
& $Py -m pip install -r experiments/audio_only/requirements-local-gpu.txt
& $Py -m pip check
```

Не создавайте окружение поверх неизвестного существующего. Для исправного готового `.venv-gpu` установку пропустите. CUDA Toolkit отдельно не нужен.

## 1. Проверки без обучения

```powershell
& "$V2/scripts/Check_GPU.ps1"
& "$V2/scripts/Diagnose.ps1" -Metadata
```

При ошибке остановитесь. Проверка должна подтвердить CUDA; диагностика моделей использует только маленькие искусственные массивы и метаданные.

## 2. Overfit и один oracle — здесь начинается обучение

```powershell
& "$V2/scripts/Quick_Diagnostic.ps1" -Execute -Resume
```

Это 150 окон для проверки запоминания и один inner oracle-запуск M3/fold 0. Посмотрите его loss/F1 в `checkpoints/.../epochs.jsonl` и `memorization_diagnostic` в `results/.../result.json`. Порог 95% — диагностическая условность, не оценка обобщения. Не запускайте большую серию механически, если здесь возникли ошибки или явная неспособность запомнить выборку.

## 3. A: pooling на внутренней валидации

```powershell
# Уберите -Execute для просмотра плана без обучения.
& "$V2/scripts/Run_Study.ps1" -Study pooling -Amp -Execute -Resume
& $Py -m experiments.audio_only_v2.select --mode detection --experiments pooling --architectures M2 M3 M4 --output "$V2/selections/pooling.json"
```

Будут проверены mean/center/attention для M2/M3/M4, пять внешних folds с внутренней валидацией, seed 17.

## 4. B: контекст с выбранным pooling

```powershell
& "$V2/scripts/Run_Study.ps1" -Study context -SelectionIndex "$V2/selections/pooling.json" -Amp -Execute -Resume
& $Py -m experiments.audio_only_v2.select --mode detection --experiments context --architectures M2 M3 M4 --output "$V2/selections/context.json"
```

Окна 0,3/0,5/1/3 с; остальные параметры внутри сравнения фиксированы.

## 5. C: learning rate и RF baseline

```powershell
& "$V2/scripts/Run_Study.ps1" -Study training -SelectionIndex "$V2/selections/context.json" -Amp -Execute -Resume
& "$V2/scripts/Run_Study.ps1" -Study final -Architectures M1 -Execute -Resume
& $Py -m experiments.audio_only_v2.select --mode detection --experiments training final --architectures M1 M2 M3 M4 --output "$V2/selections/training.json"
```

Три LR: 0.003/0.001/0.0003; максимум 50 эпох, patience 7. RF автоматически работает на CPU. Здесь ещё не используются внешние test-метрики.

## 6. E: выбор декодера по сохранённым inner-вероятностям

Этот блок не переобучает модели:

```powershell
$choices = Get-Content "$V2/selections/training.json" -Raw | ConvertFrom-Json
foreach ($foldChoice in $choices.by_fold.PSObject.Properties) {
    foreach ($modelChoice in $foldChoice.Value.PSObject.Properties) {
        & $Py -m experiments.audio_only_v2.redecode --result $modelChoice.Value.selected_result
    }
}
& $Py -m experiments.audio_only_v2.select --mode detection --experiments decoding --architectures M1 M2 M3 M4 --output "$V2/selections/decoding.json"
```

## 7. D1: oracle с параметрами, соответствующими выбранным D2-моделям

Этот блок копирует **только настройки выбранных inner-конфигураций**, меняет режим на oracle и обучает диагностические S/F-классификаторы. Отдельное имя `oracle_matched` не смешивает их с пилотом шага 2.

```powershell
foreach ($foldChoice in $choices.by_fold.PSObject.Properties) {
    foreach ($modelChoice in $foldChoice.Value.PSObject.Properties) {
        $source = Get-Content $modelChoice.Value.selected_result -Raw | ConvertFrom-Json
        $cfg = $source.config
        $cfg.experiment = 'oracle_matched'
        $cfg.mode = 'oracle'
        $cfgPath = "$V2/selections/oracle_matched_$($foldChoice.Name)_$($modelChoice.Name).json"
        $cfg | ConvertTo-Json -Depth 50 | Set-Content -LiteralPath $cfgPath -Encoding utf8NoBOM
        if ($modelChoice.Name -eq 'M1') {
            & $Py -m experiments.audio_only_v2.run --config $cfgPath --fold $foldChoice.Name --seed 17 --device cpu --resume
        } else {
            & $Py -m experiments.audio_only_v2.run --config $cfgPath --fold $foldChoice.Name --seed 17 --device cuda --require-cuda --resume
        }
    }
}
& $Py -m experiments.audio_only_v2.select --mode oracle --experiments oracle_matched --architectures M1 M2 M3 M4 --output "$V2/selections/oracle_matched.json"
```

Oracle и D2 имеют разные функции обучения/выходы. Даже при совпадении остальных настроек разность их метрик — диагностическая, не чистая оценка одной лишь ошибки локализации.

## 8. F: одноэтапная и двухэтапная системы на одинаковых настройках

```powershell
& "$V2/scripts/Run_Study.ps1" -Study two_stage -SelectionIndex "$V2/selections/training.json" -Architectures M2 M3 M4 -Amp -Execute -Resume
& $Py -m experiments.audio_only_v2.select --mode detection --experiments two_stage --architectures M2 M3 M4 --output "$V2/selections/stage_single.json"
& $Py -m experiments.audio_only_v2.select --mode two_stage --experiments two_stage --architectures M2 M3 M4 --output "$V2/selections/stage_double.json"
```

Оба варианта имеют одинаковые source splits и настройки энкодера; во втором этапе рабочего детектора используются найденные позиции, а не эталонные.

## 9. Внешняя оценка выбранных систем

Настройки уже зафиксированы внутренней валидацией. Следующие команды выполняют refit на внешней train-части и оценку на test. Нейросети: seeds 17/29/43, пять folds; RF: один seed.

```powershell
& "$V2/scripts/Full_Experiment.ps1" -SelectionIndex "$V2/selections/decoding.json" -Execute -Resume
& "$V2/scripts/Full_Experiment.ps1" -SelectionIndex "$V2/selections/oracle_matched.json" -Execute -Resume
& "$V2/scripts/Full_Experiment.ps1" -SelectionIndex "$V2/selections/stage_single.json" -Execute -Resume
& "$V2/scripts/Full_Experiment.ps1" -SelectionIndex "$V2/selections/stage_double.json" -Execute -Resume
```

Для полного внешнего сравнения **каждого заранее объявленного варианта** A/B/C, а не только выбранной конфигурации, дополнительно:

```powershell
& "$V2/scripts/Run_Study.ps1" -Study pooling -Stage outer -AllCandidates -Execute -Resume
& "$V2/scripts/Run_Study.ps1" -Study context -Stage outer -AllCandidates -Execute -Resume
& "$V2/scripts/Run_Study.ps1" -Study training -Stage outer -AllCandidates -Execute -Resume
```

Это более дорогие отдельные серии. Конфигурации выбирались отдельно внутри каждого fold: при разных выбранных настройках между folds некоторые строго фиксированные варианты могут иметь неполное покрытие всех пяти folds; отчёт отметит это и не выдаст для них полный парный интервал.

## 10. E: внешний результат каждого семейства декодеров без переобучения

Параметры каждого семейства выбираются только по inner, затем оцениваются на уже сохранённых outer-вероятностях основной серии:

```powershell
$decoderChoices = Get-Content "$V2/selections/decoding.json" -Raw | ConvertFrom-Json
$selectionHash = (Get-FileHash "$V2/selections/decoding.json" -Algorithm SHA256).Hash.ToLowerInvariant()
$mainCohort = 'selected_' + $selectionHash.Substring(0,12)
$outerFiles = Get-ChildItem -Path "$V2/results/*/result.json" -File
foreach ($file in $outerFiles) {
    $r = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
    if ($r.stage -ne 'outer' -or $r.cohort -ne $mainCohort) { continue }
    $foldEntries = $decoderChoices.by_fold.PSObject.Properties[[string]$r.fold].Value
    $reference = $foldEntries.PSObject.Properties[[string]$r.config.architecture].Value
    & $Py -m experiments.audio_only_v2.redecode_outer --outer-result $file.FullName --inner-result $reference.selected_result
}
```

## 11. G и M5 — вторичные, отдельно включаемые серии

Ниже M3/M4 — **заранее заданные** архитектуры для абляции, а не утверждение, что они оказались лучшими. Не заменяйте их исходя из внешнего рейтинга. Если нужен выбор архитектур по данным, его следует фиксировать отдельно на inner каждого fold и учитывать неполные серии в отчёте.

```powershell
& "$V2/scripts/Run_Study.ps1" -Study features -SelectionIndex "$V2/selections/training.json" -Architectures M3 M4 -Amp -Execute -Resume
& "$V2/scripts/Run_Study.ps1" -Study features -Stage outer -AllCandidates -Architectures M3 M4 -Execute -Resume
```

Дополнительный M5 требует существующего полного wav2vec-кэша; автоматически кэш не строится и веса не скачиваются:

```powershell
& "$V2/scripts/Run_Study.ps1" -Study wav2vec -Architectures M5 -Amp -Execute -Resume
& $Py -m experiments.audio_only_v2.select --mode detection --experiments wav2vec --architectures M5 --output "$V2/selections/wav2vec.json"
& "$V2/scripts/Full_Experiment.ps1" -SelectionIndex "$V2/selections/wav2vec.json" -Execute -Resume
```

Предобучение M5 — отдельный фактор. Эти дополнительные серии не нужны, чтобы получить основной результат шагов 3–10.

## 12. Итоговый отчёт

```powershell
& "$V2/scripts/Report.ps1"
```

Метрики и вероятности: `results/<run_id>/`. Веса и журнал эпох: `checkpoints/<run_id>/`. Отчёт, таблицы и графики: `reports/<fingerprint>/`. D1, D2 и overfit выводятся отдельно. Результаты не выдумываются при незавершённых экспериментах.

## Продолжение после закрытия консоли или сбоя

Повторите переменные и настройки блока 0, затем **ту же команду нужного шага**: `-Resume` уже включён в обучающие команды этой инструкции. Завершённые запуски пропускаются. Для цикла шага 7 снова прочитайте `$choices` командой из шага 6. Не меняйте AMP/батч/seed/код во время resume.

`select` отказывается переписывать существующий selection другими результатами. Если вы намеренно начали новое исследование, используйте новое имя selection и не смешивайте версии данных/кода; не удаляйте прежние результаты ради повторного запуска.

## Необязательный инференс после обучения

Путь к конкретному pipeline возьмите из поля `pipeline` нужного `result.json` (режим detection или two_stage):

```powershell
& $Py -m experiments.audio_only_v2.infer recording.wav --pipeline experiments/audio_only_v2/checkpoints/RUN_ID/pipeline.joblib --device cuda --require-cuda --output events_v2.json
```

`recording.wav` и `RUN_ID` заменяются вашими реальными путями. Pipeline внешнего fold обучен только на его train-записях. Oracle pipeline не является полноценным аудиодетектором.
