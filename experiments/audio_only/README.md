# Воспроизведение audio-only исследования

Все команды выполняются из D:\Diplom. Python 3.11, PyTorch CPU и версии остальных библиотек записываются в configs/environment.json. Существующий annotate.py и прежние результаты проекта не меняются.

```powershell
.\.venv\Scripts\python.exe experiments/audio_only/data.py
.\.venv\Scripts\python.exe experiments/audio_only/audit_checks.py
.\.venv\Scripts\python.exe experiments/audio_only/cache_wav.py
.\.venv\Scripts\python.exe experiments/audio_only/test_pipeline.py
.\.venv\Scripts\python.exe experiments/audio_only/run.py --smoke
.\.venv\Scripts\python.exe experiments/audio_only/run.py
.\.venv\Scripts\python.exe experiments/audio_only/report.py
.\.venv\Scripts\python.exe experiments/audio_only/train_demo.py
.\.venv\Scripts\python.exe experiments/audio_only/test_pipeline.py
.\.venv\Scripts\python.exe experiments/audio_only/infer.py recording.wav -o events.json
```

Пакеты устанавливаются в окружение проекта. Предобученные веса facebook/wav2vec2-base должны находиться в pretrained/. Используются config.json, preprocessor_config.json и pytorch_model.bin. При подготовке корпуса читаются исходные JSONL и сохранённые координаты ядер из .cache/improved/. Извлечение акустических признаков не вызывает ASR и не использует текст. Демо CLI принимает только аудио, параметры модели и путь сохранения JSON.

Пять внешних групповых разбиений, одно внутреннее групповое разделение, три seed для нейросетей. Признаки и веса энкодера кэшируются. Завершённые внешние запуски сохраняются атомарно и пропускаются при повторном запуске. Для изменения кода, данных или настроек создайте новый каталог результатов либо удалите только соответствующие экспериментальные кэши и прогнозы. Старые прогнозы автоматически не признаются результатом изменённого протокола.

Полный журнал находится в training.log. metrics.csv содержит результаты для каждой архитектуры, группы, seed и допуска. predictions/ содержит исходные временные события по всему аудио и счётчики ошибок. dataset_audit.json описывает ограничения покрытия. report.md формируется только из реально выполненных запусков.

Научные оценки относятся к маскированным размеченным интервалам. Демонстрационная модель обучена на всех записях и её прогноз на записи корпуса не является независимой проверкой. Временные координаты эталона являются производными от прежнего выравнивания. Права на распространение оригинального аудио и разметки требуют уточнения у правообладателей.
