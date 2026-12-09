"""Attach the manually attributed training lines to the aligned corpus words."""
import json
import sqlite3
from contextlib import closing
from html import escape
from pathlib import Path
from urllib.parse import quote

from acoustics import ROOT

MANIFEST = ROOT / "data/train_speaker_lines.jsonl"


def add_speaker_turns(db):
    db.execute("""CREATE TABLE train_speaker_lines(
        segment_id TEXT NOT NULL REFERENCES segments, line_no INTEGER NOT NULL,
        first_word INTEGER NOT NULL, last_word INTEGER NOT NULL, page_role TEXT,
        status TEXT NOT NULL, gap_before INTEGER NOT NULL, text TEXT NOT NULL,
        PRIMARY KEY(segment_id,line_no))""")
    annotations = {}
    for row in map(json.loads, MANIFEST.read_text(encoding="utf-8").splitlines()):
        key = row["segment"], row["line"]
        if key in annotations:
            raise ValueError(f"Duplicate speaker annotation: {key}")
        annotations[key] = row
    segments = db.execute("""SELECT segment_id, plain_text FROM segments JOIN recordings USING(record_id)
        WHERE split='train' AND annotation LIKE '%.png'""")
    for seg, plain in segments:
        words = db.execute("SELECT word_index, char_offset FROM words WHERE segment_id=? ORDER BY word_index",
                           (seg,)).fetchall()
        offset = used = 0
        for line_no, line in enumerate(plain.splitlines(keepends=True), 1):
            entry = annotations.pop((seg, line_no))
            line_text = " ".join(line.split())
            indices = [i for i, pos in words if offset <= pos < offset + len(line)]
            if line_text != entry["text"] or not indices or indices[0] != used:
                raise ValueError(f"Speaker annotation does not match {seg}, line {line_no}")
            status = entry.get("status", "page")
            role = entry["page_role"]
            if status not in {"page", "group", "needs_listening", "unattributed"} or (
                    (role is None) != (status == "unattributed")):
                raise ValueError(f"Invalid attribution in {seg}, line {line_no}")
            db.execute("INSERT INTO train_speaker_lines VALUES (?,?,?,?,?,?,?,?)",
                       (seg, line_no, indices[0], indices[-1], role, status, entry.get("gap_before", False), line_text))
            offset += len(line)
            used = indices[-1] + 1
        if used != len(words):
            raise ValueError(f"Unattributed trailing words in {seg}")
    if annotations:
        raise ValueError(f"Unexpected speaker annotations: {list(annotations)}")
    db.execute("""CREATE VIEW train_word_speakers AS
        SELECT s.record_id,w.segment_id,w.word_id,w.word_index,w.text,w.start_s,w.end_s,w.issues,
               l.line_no,l.page_role,l.status,
               CASE WHEN l.status IN ('page','group') THEN s.record_id || ':' || l.page_role END AS role_id,
               CASE WHEN w.word_index=l.first_word THEN l.gap_before ELSE 0 END AS gap_before
        FROM words w JOIN segments s USING(segment_id) JOIN train_speaker_lines l
          ON l.segment_id=w.segment_id AND w.word_index BETWEEN l.first_word AND l.last_word""")
    db.execute("""CREATE VIEW train_speaker_boundaries AS
        WITH adjacent AS (
          SELECT *, lag(word_id) OVER seq AS left_word_id, lag(role_id) OVER seq AS left_role,
                 lag(end_s) OVER seq AS left_end_s, lag(issues) OVER seq AS left_issues
          FROM train_word_speakers
          WINDOW seq AS (PARTITION BY record_id ORDER BY start_s,end_s,word_index)
        )
        SELECT record_id,left_word_id,word_id AS right_word_id,left_role,role_id AS right_role,
               left_end_s,start_s AS right_start_s,gap_before,
               CASE WHEN gap_before=0 THEN left_role <> role_id END AS speaker_change,
               CASE WHEN gap_before=0 AND issues='[]' AND left_issues='[]' THEN 1 ELSE 0 END AS timing_ok
        FROM adjacent WHERE left_word_id IS NOT NULL""")


def export_page(db):
    body = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Говорящие в диалогах</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:62rem;margin:2rem auto;padding:0 1rem}'
            'audio{max-width:100%} li{margin:.65rem 0}button{cursor:pointer}small{color:#555}</style>',
            '<h1>Говорящие в обучающих диалогах</h1>',
            '<p>Кнопка воспроизводит выровненный отрывок. Время дано в секундах от начала записи. '
            'Имя обозначает роль по исходной странице. Смена роли и слышимая пауза размечаются отдельно.</p>']
    statuses = {"page": "", "group": "групповая реплика", "unattributed": "говорящий не указан",
                "needs_listening": "спорная атрибуция на странице"}
    for n, audio, annotation in db.execute("""SELECT record_id,audio,annotation FROM recordings
            WHERE record_id IN (SELECT record_id FROM train_word_speakers) ORDER BY record_id"""):
        body.extend([f'<details><summary>№ {n} · {escape(Path(annotation).stem.split("_",1)[1])}</summary>',
                     f'<p><a href="../{quote(annotation)}">Страница фонетиста</a></p>',
                     f'<audio controls preload="none" src="../{quote(audio)}"></audio><ol>'])
        rows = db.execute("""SELECT l.text,l.page_role,l.status,a.start_s,z.end_s,
                b.speaker_change,b.gap_before,b.timing_ok FROM train_speaker_lines l
                JOIN segments s USING(segment_id)
                JOIN words a ON a.segment_id=l.segment_id AND a.word_index=l.first_word
                JOIN words z ON z.segment_id=l.segment_id AND z.word_index=l.last_word
                LEFT JOIN train_speaker_boundaries b ON b.right_word_id=a.word_id
                WHERE s.record_id=? ORDER BY a.start_s""", (n,))
        for line, role, status, start, end, change, gap, timing in rows:
            note = [statuses[status]]
            if gap:
                note.append("пропуск текста перед строкой")
            elif change is not None:
                note.append("смена говорящего" if change else "тот же говорящий")
            elif timing is not None:
                note.append("смена не установлена")
            if timing == 0 and not gap:
                note.append("время стыка требует проверки")
            info = " · ".join(filter(None, note))
            body.append(f'<li><button data-start="{start}" data-end="{end}">{start:.2f}–{end:.2f} с</button> '
                        f'<b>{escape(role or "Без подписи")}</b> <span lang="en">{escape(line)}</span>'
                        f' <small>{info}</small></li>')
        body.append("</ol></details>")
    body.append("""<script>
    document.addEventListener('click', event => {
      const b = event.target.closest('button[data-start]');
      if (!b) return;
      const a = b.closest('details').querySelector('audio');
      document.querySelectorAll('audio').forEach(player => player.pause());
      const play = () => {
        a.currentTime = Number(b.dataset.start);
        a.ontimeupdate = () => {
          if (a.currentTime >= Number(b.dataset.end)) { a.pause(); a.ontimeupdate = null; }
        };
        a.play();
      };
      if (a.readyState) play(); else { a.onloadedmetadata = () => { a.onloadedmetadata = null; play(); }; a.load(); }
    });
    </script></html>""")
    (ROOT / "results/train_speaker_turns.html").write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    with closing(sqlite3.connect((ROOT / "data/corpus_v1.sqlite3").as_uri() + "?mode=ro", uri=True)) as corpus:
        export_page(corpus)
