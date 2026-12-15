#!/usr/bin/env python3
"""Putchi Video Studio robot.

Claims video jobs from Supabase, makes the videos, uploads them, and reports back.
Job kinds:
  reel     clips -> cut silences, join, 9:16, animated word captions, hook title, logo, end card
  title    animated title / intro / outro text
  product  product photos -> animated product video with title, price and call to action
  website  web page -> smooth scrolling product video
  resize   any video -> 9:16, 1:1, 4:5 with blurred background and logo
Run:  python robot.py            (process queued jobs)
      python robot.py --local job.json  (test without Supabase)
"""
import json, math, os, re, shutil, subprocess, sys, tempfile, time, html
from pathlib import Path
import requests

API = os.environ.get("VIDEO_API", "https://jjumcjvwaigtfjrpygje.supabase.co/functions/v1/video-worker")
TOKEN = os.environ.get("VIDEO_WORKER_TOKEN", "")
FPS = 30
SIZES = {"9x16": (1080, 1920), "1x1": (1080, 1080), "4x5": (1080, 1350), "16x9": (1920, 1080)}
BRAND = {"name": "putchi", "green": "#1f6b4f", "mint": "#e3f6f0", "ink": "#1d1d1b", "accent": "#ffd23f"}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-800:]}")
    return r.stdout


def probe(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
               "-of", "json", str(path)])
    j = json.loads(out)
    dur = float(j.get("format", {}).get("duration") or 0)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    a = any(s.get("codec_type") == "audio" for s in j.get("streams", []))
    return dur, (v or {}).get("width"), (v or {}).get("height"), a


def esc_ff(text):
    """Escape text for ffmpeg drawtext."""
    return str(text).replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart"]

# ------------------------------------------------------------------ reel


def cover_filter(w, h):
    return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={FPS}"


def speech_segments(path, dur, noise="-32dB", min_sil=0.45, pad=0.12):
    """Returns [(start, end)] of the parts with sound, from ffmpeg silencedetect."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af",
                        f"silencedetect=noise={noise}:d={min_sil}", "-f", "null", "-"],
                       capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    keep, t = [], 0.0
    for i, s in enumerate(starts):
        if s - t > 0.25:
            keep.append((max(0, t - pad), min(dur, s + pad)))
        t = ends[i] if i < len(ends) else dur
    if dur - t > 0.25:
        keep.append((max(0, t - pad), dur))
    return keep or [(0, dur)]


def normalize_clip(src, dst, w, h, segments=None):
    dur, _, _, has_audio = probe(src)
    vf = cover_filter(w, h)
    if segments and len(segments) > 1:
        sel = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in segments)
        vf = f"select='{sel}',setpts=N/FRAME_RATE/TB," + vf
        af = f"aselect='{sel}',asetpts=N/SR/TB,aresample=48000"
    else:
        af = "aresample=48000"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest"]
        cmd += ["-vf", vf, "-map", "0:v", "-map", "1:a"]
    else:
        cmd += ["-vf", vf, "-af", af]
    run(cmd + ENC + [str(dst)])


def concat(parts, dst):
    lst = dst.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    run(["ffmpeg", "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst)] + ENC + [str(dst)])


def transcribe(path, lang):
    from faster_whisper import WhisperModel
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
    segs, info = model.transcribe(str(path), language=None if lang in (None, "", "auto") else lang,
                                  word_timestamps=True, vad_filter=True)
    words = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                words.append((w.start, w.end, t))
    log(f"Captions: {len(words)} words, language {info.language}")
    return words


def ass_time(t):
    t = max(0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def captions_ass(words, w, h, path):
    """Word-by-word captions: 3 words per line, the spoken word highlighted, Putchi style."""
    size = int(w * 0.068)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Noto Sans,{size},&H00FFFFFF,&H00FFFFFF,&H00141414,&H64000000,-1,0,0,0,100,100,0,0,1,{max(4, size // 9)},2,2,60,60,{int(h * 0.27)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hi = "&H003FD2FF&"  # Putchi yellow in ASS BGR
    lines = []
    for i in range(0, len(words), 3):
        group = words[i:i + 3]
        for j, (s, e, _) in enumerate(group):
            end = group[j + 1][0] if j + 1 < len(group) else e + 0.15
            txt = " ".join(("{\\c" + hi + "\\fscx108\\fscy108}" + g[2].replace("{", "").replace("}", "") + "{\\r}")
                           if k == j else g[2].replace("{", "").replace("}", "")
                           for k, g in enumerate(group))
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(end)},Cap,,0,0,0,,{txt}")
    Path(path).write_text(head + "\n".join(lines), encoding="utf-8")


def end_card(dst, w, h, line1, line2, secs=2.5):
    html_page = f"""<div class="c"><div class="b">{html.escape(BRAND['name'])}</div>
<div class="l1">{html.escape(line1)}</div><div class="l2">{html.escape(line2)}</div></div>"""
    css = f""".c{{position:absolute;inset:0;background:{BRAND['green']};display:grid;place-content:center;text-align:center;color:#fff}}
.b{{font:700 {int(w*.16)}px/1 'Noto Sans',sans-serif;letter-spacing:-2px;animation:pop .7s cubic-bezier(.2,1.4,.4,1) both}}
.l1{{font:600 {int(w*.05)}px/1.3 'Noto Sans',sans-serif;margin-top:{int(w*.04)}px;animation:up .6s .35s both}}
.l2{{font:500 {int(w*.038)}px/1.3 'Noto Sans',sans-serif;opacity:.85;margin-top:{int(w*.02)}px;animation:up .6s .55s both}}
@keyframes pop{{from{{transform:scale(.6);opacity:0}}}}@keyframes up{{from{{transform:translateY(40px);opacity:0}}}}"""
    render_html(css, html_page, w, h, secs, dst)


def reel(job, files, out):
    o = job["options"]
    w, h = SIZES["9x16"]
    clips = [f for f in files if f.suffix.lower() in (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".3gp")]
    music = next((f for f in files if f.suffix.lower() in (".mp3", ".m4a", ".wav", ".aac")), None)
    if not clips:
        raise RuntimeError("Upload at least one video clip")
    parts = []
    for i, c in enumerate(clips):
        dur = probe(c)[0]
        segs = speech_segments(c, dur) if o.get("cut_silence", True) else None
        if segs:
            log(f"Clip {i+1}: kept {sum(b-a for a, b in segs):.1f}s of {dur:.1f}s")
        p = out / f"part{i}.mp4"
        normalize_clip(c, p, w, h, segs)
        parts.append(p)
    joined = out / "joined.mp4"
    concat(parts, joined) if len(parts) > 1 else shutil.copy(parts[0], joined)

    vf = []
    if o.get("captions", True):
        words = transcribe(joined, o.get("lang", "auto"))
        if words:
            captions_ass(words, w, h, out / "cap.ass")
            vf.append(f"ass={out / 'cap.ass'}")
    hook = (o.get("hook") or "").strip()
    if hook:
        vf.append(f"drawtext=text='{esc_ff(hook)}':font='Noto Sans':fontsize={int(w*.062)}:fontcolor=black:"
                  f"box=1:boxcolor=white@0.95:boxborderw=28:x=(w-tw)/2:y=h*0.13:enable='lt(t,3)'")
    vf.append(f"drawtext=text='{esc_ff(BRAND['name'])}':font='Noto Sans':fontsize={int(w*.042)}:"
              f"fontcolor=white@0.9:shadowcolor=black@0.5:shadowx=2:shadowy=2:x=w-tw-48:y=56")
    styled = out / "styled.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(joined)]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music), "-filter_complex",
                f"[0:v]{','.join(vf)}[v];[1:a]volume=0.12[m];[0:a][m]amix=inputs=2:duration=first:dropout_transition=0[a]",
                "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-vf", ",".join(vf)]
    run(cmd + ENC + [str(styled)])

    final = styled
    if o.get("end_card", True):
        card = out / "card.mp4"
        end_card(card, w, h, o.get("end_line1") or "Shop now at theputchi.com",
                 o.get("end_line2") or "Comfort for every mother")
        final = out / "final.mp4"
        concat([styled, card], final)
    return export_sizes(final, out, o.get("sizes") or ["9x16"], "reel")

# ------------------------------------------------------------------ resize / export


def fit_blur(src, dst, w, h):
    flt = (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=30:2,eq=brightness=-0.08[bg];"
           f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={FPS}[v]")
    has_audio = probe(src)[3]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest", "-filter_complex", flt, "-map", "[v]", "-map", "1:a"]
    else:
        cmd += ["-filter_complex", flt, "-map", "[v]", "-map", "0:a"]
    run(cmd + ENC + [str(dst)])


def export_sizes(master, out, sizes, stem):
    results = []
    mw, mh = probe(master)[1:3]
    for s in sizes:
        if s not in SIZES:
            continue
        w, h = SIZES[s]
        dst = out / f"{stem}_{s}.mp4"
        if (w, h) == (mw, mh):
            shutil.copy(master, dst)
        elif s == "16x9":
            fit_blur(master, dst, w, h)
        else:  # crop from the vertical master keeps faces large
            run(["ffmpeg", "-y", "-hide_banner", "-i", str(master), "-vf", cover_filter(w, h)] + ENC + [str(dst)])
        results.append(dst)
    return results


def resize(job, files, out):
    o = job["options"]
    vids = [f for f in files if f.suffix.lower() in (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".3gp")]
    if not vids:
        raise RuntimeError("Upload at least one video")
    res = []
    for i, v in enumerate(vids):
        for s in o.get("sizes") or ["9x16", "1x1", "4x5"]:
            if s in SIZES:
                dst = out / f"video{i+1}_{s}.mp4"
                fit_blur(v, dst, *SIZES[s])
                res.append(dst)
    return res

# ------------------------------------------------------------------ HTML animation engine


def render_html(css, body, w, h, secs, dst, scale=1.0, before_frame=None, page_url=None):
    """Renders an HTML/CSS animation (or a live page) frame by frame into an MP4.
    CSS animations are paused and stepped to each frame time, so every frame is exact."""
    from playwright.sync_api import sync_playwright
    frames = int(round(secs * FPS))
    vw, vh = int(w / scale), int(h / scale)
    tmp = Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--disable-web-security"])
        pg = b.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=scale)
        if page_url:
            pg.goto(page_url, wait_until="networkidle", timeout=60000)
            pg.add_style_tag(content=css or "")
        else:
            pg.set_content(f"<!doctype html><html><head><meta charset=utf-8><style>html,body{{margin:0;width:{vw}px;height:{vh}px;overflow:hidden;background:#000}}{css}</style></head><body>{body}</body></html>",
                           wait_until="load")
        pg.wait_for_timeout(300)
        ff = subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS),
                               "-i", "-", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
                               "-vf", f"scale={w}:{h},setsar=1"] + ENC + [str(dst)], stdin=subprocess.PIPE)
        for i in range(frames):
            t = i / FPS
            if before_frame:
                before_frame(pg, t, secs)
            pg.evaluate(f"""() => {{ for (const a of document.getAnimations()) {{ a.pause(); a.currentTime = {t*1000}; }} }}""")
            ff.stdin.write(pg.screenshot(type="jpeg", quality=92))
        ff.stdin.close()
        ff.wait()
        b.close()
    shutil.rmtree(tmp, ignore_errors=True)
    if ff.returncode != 0:
        raise RuntimeError("Frame encoding failed")


def title(job, files, out):
    o = job["options"]
    w, h = SIZES.get(o.get("size") or "9x16")
    style = o.get("style") or "title"
    main, sub = (o.get("text") or "New collection").strip(), (o.get("subtext") or "").strip()
    secs = float(o.get("duration") or (4 if style != "outro" else 3.5))
    bg = {"intro": BRAND["green"], "outro": BRAND["green"], "title": BRAND["mint"]}.get(style, BRAND["mint"])
    fg = "#fff" if style in ("intro", "outro") else BRAND["ink"]
    words = "".join(f'<span style="animation-delay:{0.25+i*0.12:.2f}s">{html.escape(x)}</span> ' for i, x in enumerate(main.split()))
    fs = int(w * (0.12 if len(main) < 18 else 0.09))
    css = f"""body{{background:{bg}!important}}
.c{{position:absolute;inset:0;display:grid;place-content:center;text-align:center;padding:0 {int(w*.08)}px;color:{fg};font-family:'Noto Sans',sans-serif}}
.k{{font-size:{int(w*.035)}px;letter-spacing:6px;text-transform:uppercase;opacity:.8;animation:fade .5s both}}
.m{{font-weight:800;font-size:{fs}px;line-height:1.05;margin:{int(w*.03)}px 0;letter-spacing:-1px}}
.m span{{display:inline-block;animation:rise .65s cubic-bezier(.2,1.2,.3,1) both}}
.s{{font-size:{int(w*.045)}px;line-height:1.35;opacity:.9;animation:fade .6s {0.45+len(main.split())*0.12:.2f}s both}}
.bar{{width:{int(w*.18)}px;height:{max(6,int(w*.008))}px;background:{BRAND['accent']};margin:{int(w*.03)}px auto 0;transform-origin:left;animation:grow .6s .2s both}}
.out{{animation:leave .45s {secs-0.45:.2f}s both}}
@keyframes rise{{from{{transform:translateY(60%);opacity:0}}}}@keyframes fade{{from{{opacity:0}}}}
@keyframes grow{{from{{transform:scaleX(0)}}}}@keyframes leave{{to{{opacity:0;transform:scale(1.04)}}}}"""
    body = f"""<div class="c out"><div class="k">{html.escape(BRAND['name'])}</div><div class="m">{words}</div>
{('<div class="s">'+html.escape(sub)+'</div>') if sub else ''}<div class="bar"></div></div>"""
    dst = out / f"{style}_{o.get('size') or '9x16'}.mp4"
    render_html(css, body, w, h, secs, dst)
    return [dst]


def product(job, files, out):
    o = job["options"]
    w, h = SIZES.get(o.get("size") or "9x16")
    imgs = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")][:8]
    if not imgs:
        raise RuntimeError("Upload 1 to 8 product photos")
    per = float(o.get("seconds_per_photo") or 2.2)
    secs = per * len(imgs) + 3.0
    import base64
    def uri(p):
        mime = "image/png" if p.suffix.lower() == ".png" else "image/webp" if p.suffix.lower() == ".webp" else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    slides = "".join(
        f'<div class="sl" style="animation-delay:{i*per:.2f}s"><img src="{uri(p)}" style="animation-delay:{i*per:.2f}s;animation-duration:{per+0.6:.2f}s"></div>'
        for i, p in enumerate(imgs))
    name, price, mrp = (o.get("title") or "").strip(), (o.get("price") or "").strip(), (o.get("mrp") or "").strip()
    cta = (o.get("cta") or "Shop now at theputchi.com").strip()
    tend = per * len(imgs)
    css = f"""body{{background:{BRAND['ink']}!important}}
.sl{{position:absolute;inset:0;overflow:hidden;opacity:0;animation:show {per+0.6:.2f}s linear both}}
.sl img{{width:100%;height:100%;object-fit:cover;animation:kb linear both}}
.sl:nth-child(even) img{{animation-name:kb2}}
@keyframes show{{0%{{opacity:0}}12%{{opacity:1}}88%{{opacity:1}}100%{{opacity:0}}}}
@keyframes kb{{from{{transform:scale(1.02)}}to{{transform:scale(1.14) translate(-2%,-2%)}}}}
@keyframes kb2{{from{{transform:scale(1.14) translate(2%,1%)}}to{{transform:scale(1.02)}}}}
.tag{{position:absolute;left:{int(w*.06)}px;right:{int(w*.06)}px;bottom:{int(h*.09)}px;background:#fff;border-radius:{int(w*.04)}px;padding:{int(w*.045)}px;font-family:'Noto Sans',sans-serif;box-shadow:0 20px 60px rgba(0,0,0,.35);animation:tagin .7s .4s cubic-bezier(.2,1.3,.3,1) both, tagout .4s {tend-0.3:.2f}s both}}
.tn{{font-weight:800;font-size:{int(w*.058)}px;line-height:1.1;color:{BRAND['ink']}}}
.tp{{margin-top:{int(w*.02)}px;font-size:{int(w*.06)}px;font-weight:800;color:{BRAND['green']}}}
.tp s{{font-size:{int(w*.04)}px;color:#888;font-weight:500;margin-left:12px}}
@keyframes tagin{{from{{transform:translateY(130%)}}}}@keyframes tagout{{to{{transform:translateY(160%)}}}}
.end{{position:absolute;inset:0;background:{BRAND['green']};color:#fff;display:grid;place-content:center;text-align:center;font-family:'Noto Sans',sans-serif;opacity:0;animation:endin .5s {tend-0.2:.2f}s both}}
.end b{{display:block;font-size:{int(w*.15)}px;letter-spacing:-2px}}.end span{{font-size:{int(w*.05)}px}}
@keyframes endin{{from{{opacity:0;transform:scale(1.06)}}to{{opacity:1;transform:none}}}}"""
    price_html = f'<div class="tp">₹{html.escape(price)}{f"<s>₹{html.escape(mrp)}</s>" if mrp else ""}</div>' if price else ""
    body = f"""{slides}{f'<div class="tag"><div class="tn">{html.escape(name)}</div>{price_html}</div>' if name or price else ''}
<div class="end"><div><b>{html.escape(BRAND['name'])}</b><span>{html.escape(cta)}</span></div></div>"""
    dst = out / f"product_{o.get('size') or '9x16'}.mp4"
    render_html(css, body, w, h, secs, dst)
    return [dst]


def website(job, files, out):
    o = job["options"]
    url = (o.get("url") or "").strip()
    if not re.match(r"^https://[^\s]+$", url):
        raise RuntimeError("Give a full https:// page address")
    w, h = SIZES.get(o.get("size") or "9x16")
    secs = float(o.get("duration") or 12)
    scale = 2.5 if w < h else 1.5
    state = {}

    def step(pg, t, total):
        if "max" not in state:
            pg.evaluate("() => { document.documentElement.style.scrollBehavior='auto'; for (const s of ['[id*=cookie]','[class*=popup]','[class*=modal]']) document.querySelectorAll(s).forEach(e=>e.remove()); }")
            state["max"] = pg.evaluate("() => Math.max(0, document.documentElement.scrollHeight - innerHeight)")
        u = min(1, max(0, (t - 0.8) / max(0.1, total - 1.6)))
        ease = u * u * (3 - 2 * u)  # smooth start and stop
        y = int(min(state["max"], innerish(state["max"])) * ease)
        pg.evaluate(f"() => window.scrollTo(0, {y})")

    def innerish(m):
        return min(m, 6000)

    raw = out / "site_raw.mp4"
    render_html("", "", w, h, secs, raw, scale=scale, before_frame=step, page_url=url)
    # gentle zoom-in for a cinematic feel, plus logo
    final = out / f"website_{o.get('size') or '9x16'}.mp4"
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(raw), "-vf",
         f"zoompan=z='min(1+0.0006*on,1.06)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={FPS},"
         f"drawtext=text='{esc_ff(BRAND['name'])}':font='Noto Sans':fontsize={int(w*.042)}:fontcolor=white:box=1:boxcolor={BRAND['green']}@0.9:boxborderw=18:x=w-tw-48:y=56"]
        + ENC + [str(final)])
    return [final]


KINDS = {"reel": reel, "title": title, "product": product, "website": website, "resize": resize}

# ------------------------------------------------------------------ Supabase plumbing


def api(op, method="POST", **kw):
    r = requests.request(method, f"{API}?op={op}" + "".join(f"&{k}={v}" for k, v in kw.pop("params", {}).items()),
                         headers={"x-worker-token": TOKEN}, timeout=60, **kw)
    r.raise_for_status()
    return r.json()


def process(job, inputs):
    LOG.clear()
    work = Path(tempfile.mkdtemp(prefix="job-"))
    try:
        files = []
        for i, it in enumerate(inputs):
            name = Path(it["path"]).name
            dst = work / f"in{i}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
            with requests.get(it["url"], stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    shutil.copyfileobj(r.raw, f)
            files.append(dst)
        log(f"Job {job['id']} ({job['kind']}): {len(files)} input files")
        t0 = time.time()
        results = KINDS[job["kind"]](job, files, work)
        outputs = []
        for p in results:
            up = api("upload", params={"job": job["id"], "name": p.name})
            with open(p, "rb") as f:
                r = requests.put(up["signedUrl"], data=f, headers={"Content-Type": "video/mp4", "x-upsert": "true"}, timeout=600)
            r.raise_for_status()
            outputs.append({"name": p.name, "path": up["path"], "seconds": round(probe(p)[0], 1)})
        log(f"Done in {time.time()-t0:.0f}s: {', '.join(o['name'] for o in outputs)}")
        api("done", json={"job": job["id"], "outputs": outputs, "log": "\n".join(LOG)})
    except Exception as e:
        log("FAILED:", e)
        api("fail", json={"job": job["id"], "error": str(e), "log": "\n".join(LOG)})
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--local":
        job = json.loads(Path(sys.argv[2]).read_text())
        out = Path(job.get("out", "out"))
        out.mkdir(exist_ok=True)
        res = KINDS[job["kind"]](job, [Path(p) for p in job.get("files", [])], out)
        print("\n".join(map(str, res)))
        return
    if not TOKEN:
        sys.exit("VIDEO_WORKER_TOKEN is not set")
    for _ in range(int(os.environ.get("MAX_JOBS", "6"))):
        c = api("claim")
        if not c.get("job"):
            break
        process(c["job"], c["inputs"])


if __name__ == "__main__":
    main()
