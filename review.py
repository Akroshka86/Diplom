"""Export three pilot pages with playable, time-aligned reference events."""
from html import escape
import json
import re
from difflib import SequenceMatcher
from urllib.parse import quote

import numpy as np
from acoustics import ROOT, RATE, pitch_track, read_audio

TEMPLATE = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка пилотных записей</title>
<style>body{font:17px/1.6 system-ui;max-width:84ch;margin:2rem auto;padding:0 1rem;color:#242324}
section{margin:2rem 0}article{white-space:pre-wrap}button{background:white;color:inherit;font:inherit;border:0;padding:0;cursor:pointer}
button:hover,button:focus{background:#ffdfaa}b{color:#95390a}.issue{text-decoration:underline dotted #ac4231}
audio{width:100%}svg{display:block;width:100%;height:130px;background:#f8f6f1}small{color:#514e49}</style>
<h1>Проверка пилотных записей</h1>
<p>Нажмите слог или знак паузы, чтобы услышать участок с коротким контекстом. Метки перенесены со страниц фонетиста и укрупнены: ˈ — выделенность, ○ — полуударность, | — пауза. Пунктир отмечает слова для проверки. Границы гласных определены автоматически.</p>
BODY
<script>
for(const area of document.querySelectorAll('section')){
 const player=area.querySelector('audio'),status=area.querySelector('output'),graph=area.querySelector('svg');
 const tracks=JSON.parse(area.querySelector('script').textContent); let until=null,active=null;
 const stop=()=>{if(until!==null && player.currentTime>=until){player.pause();until=null;}};
 player.addEventListener('timeupdate',stop);
 function tick(){if(!player.paused){stop();requestAnimationFrame(tick)}}
 player.addEventListener('play',()=>{document.querySelectorAll('audio').forEach(a=>{if(a!==player)a.pause()});tick()});
 player.addEventListener('pointerdown',()=>{until=null});
 area.querySelectorAll('button').forEach(btn=>btn.onclick=()=>{
  const s=+btn.dataset.start,e=+btn.dataset.end,lo=Math.max(0,s-.30),hi=e+.30;
  until=hi;player.currentTime=lo;player.play().catch(err=>{status.textContent=err.message});
  if(active)active.removeAttribute('aria-current');active=btn;btn.setAttribute('aria-current','true');
  status.textContent=btn.title;
  const rows=tracks.filter(r=>r[0]>=lo && r[0]<=hi),xx=t=>((t-lo)/(hi-lo)*700).toFixed(2);
  let lines='<rect x="'+xx(s)+'" width="'+Math.max(1,xx(e)-xx(s))+'" height="120" fill="#e3e1d8"/>';
  for(const [col,low,high,color] of [[1,60,460,'#244d9a'],[2,-65,0,'#a13e12']]){
   let d='',pen='M';
   for(const r of rows){
    if(r[col]===null){pen='M';continue}
    const y=115-110*Math.min(1,Math.max(0,(r[col]-low)/(high-low)));
    d+=pen+xx(r[0])+' '+y.toFixed(2)+' ';pen='L'
   }
   lines+='<path d="'+d+'" stroke="'+color+'" stroke-width="2" fill="none"/>'
  }
  graph.innerHTML=lines;
 });
}
</script></html>"""


def button(label, s, e, info, issue=False):
    return (f'<button class="{"issue" if issue else ""}" data-start="{s}" data-end="{e}" '
            f'title="{escape(info, quote=True)}">{label}</button>')


def section(n):
    r = json.loads((ROOT / f"results/alignments/{n}.json").read_text(encoding="utf-8"))
    audio = ROOT/"Dataset/Dataset"/r["audio"]
    page = next(p for p in audio.parent.glob(f"{n}_*") if p.suffix.lower() in {".pdf",".png"})
    words = r["words"]
    text, out, cursor = r["text"], [], 0
    for i,w in enumerate(words):
        out.append(escape(text[cursor:w["offset"]]))
        cursor=w["offset"]+len(w["text"])
        ns=w["nuclei"]
        issue=bool(w["issues"]) or not w["spelling_aligned"]
        if not w["spelling_aligned"]:
            out.append(button(escape(w["text"]),w["start"],w["end"],"Проверить привязку слогов · "+w["text"],True))
        else:
            for j,s in enumerate(ns):
                k=s["char"]
                stop=ns[j+1]["char"] if j+1<len(ns) else len(w["text"])
                mark=w["marks"].get(str(k))
                symbol={"*":"<b>ˈ</b>","~":"<b>○</b>"}.get(mark,"")
                level=f'{s["energy"]:.1f} дБ'
                info=f'{w["text"]} · {s["phone"]} · {s["start"]:.2f}–{s["end"]:.2f} с · {level}'
                if w["issues"]:
                    info+=" · проверить по аудио"
                out.append(button(symbol+escape(w["text"][k:stop]),s["start"],s["end"],info,issue))
        if w["pause"]:
            e=words[i+1]["start"] if i+1<len(words) else w["end"]
            out.append(button("<b> |</b>",w["end"],max(w["end"],e),"Граница после "+w["text"]))
    out.append(escape(text[cursor:]))
    x=read_audio(audio)
    start=0
    plot_end=len(x) if n in (1,37) else round((r["end"]+.4)*RATE)
    times,pitch,energy=pitch_track(x[:plot_end])
    data=[[round(float(t+start/RATE),3),round(float(f),1) if np.isfinite(f) else None,round(float(db),1)]
          for t,f,db in zip(times,pitch,energy)]
    draft=json.loads((ROOT/f"data/asr/{n}.json").read_text(encoding="utf-8"))
    if n==42:
        draft=[w for w in draft if w["start"]<r["words"][-1]["end"]]
    matcher=SequenceMatcher(None,[w["key"] for w in words],
                            [re.sub(r"[^a-z0-9']","",w["text"].lower()) for w in draft],autojunk=False)
    diffs=[]
    for kind,a,b,c,d in matcher.get_opcodes():
        if kind=="equal":
            continue
        fragment=draft[c:d] or words[a:b]
        source=" ".join(w["text"] for w in words[a:b]) or "—"
        recognized=" ".join(w["text"] for w in draft[c:d]) or "—"
        info=f'{fragment[0]["start"]:.2f}–{fragment[-1]["end"]:.2f} с'
        diffs.append("<li>"+button(escape(info),fragment[0]["start"],fragment[-1]["end"],info)
                     +" · страница: "+escape(source)+" · ASR: "+escape(recognized)+"</li>")
    return (f'<section><h2>{escape(audio.stem.replace("_"," ",1))}</h2>'
            f'<a href="../Dataset/Dataset/{quote(page.name)}">Страница фонетиста</a>'
            f'<audio controls preload="metadata" src="../Dataset/Dataset/{quote(audio.name)}"></audio>'
            f'<article lang="en">{"".join(out)}</article><p><output>Выберите участок текста</output></p>'
            '<svg viewBox="0 0 700 120" role="img" aria-label="График основного тона и уровня сигнала"></svg>'
            '<small>Синяя линия — F0 (60–460 Гц), оранжевая — уровень сигнала (−65…0 дБ). '
            'Серая полоса — выбранный интервал.</small>'
            '<details><summary>Расхождения страницы и автоматической расшифровки</summary>'
            f'<ul>{"".join(diffs)}</ul></details>'
            f'<script type="application/json">{json.dumps(data,separators=(",",":"))}</script></section>')


if __name__=="__main__":
    (ROOT/"results/pilot.html").write_text(TEMPLATE.replace("BODY","".join(section(n) for n in (1,37,42))),encoding="utf-8")

