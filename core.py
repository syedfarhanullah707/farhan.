"""Backend logic for NotebookAI: extraction, retrieval, LLM (Groq), TTS, slides, video."""
import io, json, os, re, subprocess, tempfile, textwrap
from math import log

MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]
_state = {"key": None, "model": MODELS[0]}


# ---------------------------------------------------------------- sources
def extract_text(name: str, data: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in r.pages)
    if ext == "docx":
        import docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def fetch_url(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        t.decompose()
    return re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n")).strip()


def build_context(sources: dict, max_chars: int) -> str:
    """Concatenate sources, sharing the character budget evenly."""
    if not sources:
        return ""
    per = max(1000, max_chars // len(sources))
    return "\n\n".join(f"### SOURCE: {n}\n{t[:per]}" for n, t in sources.items())


def _tok(s):
    return re.findall(r"[a-z0-9]{3,}", s.lower())


def retrieve(sources: dict, query: str, k=5, size=1200) -> list:
    chunks = []
    for n, t in sources.items():
        for i in range(0, len(t), size - 150):
            chunks.append((n, t[i:i + size]))
    if not chunks:
        return []
    q = set(_tok(query))
    df = {w: sum(1 for _, c in chunks if w in c.lower()) for w in q}
    N = len(chunks)

    def score(c):
        toks = _tok(c)
        return sum(toks.count(w) * log(1 + N / (1 + df[w])) for w in q) / (1 + len(toks) ** 0.3)

    return sorted(chunks, key=lambda x: score(x[1]), reverse=True)[:k]


# ---------------------------------------------------------------- LLM
def configure(api_key: str, model: str):
    _state["key"], _state["model"] = api_key, model


def llm_call(system, user, json_mode=False, temperature=0.4, task="", history=None):
    from groq import Groq
    client = Groq(api_key=_state["key"])
    msgs = [{"role": "system", "content": system}] + (history or []) + [{"role": "user", "content": user}]
    kw = dict(model=_state["model"], messages=msgs, temperature=temperature, max_tokens=4096)
    try:
        if json_mode:
            return client.chat.completions.create(response_format={"type": "json_object"}, **kw).choices[0].message.content
    except Exception:
        pass  # some models reject json mode; fall through to plain call
    return client.chat.completions.create(**kw).choices[0].message.content


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("Model did not return valid JSON. Try again.")
        return json.loads(m.group(0))


SYS = "You are a careful research assistant. Use ONLY the provided sources. Do not invent facts."


def _gen(task, instruction, ctx, json_mode=False, extra=""):
    user = f"{instruction}\n{extra}\n\nSOURCES:\n{ctx}"
    out = llm_call(SYS, user, json_mode=json_mode, task=task)
    return parse_json(out) if json_mode else out


def study_guide(ctx):
    return _gen("study_guide", "Write a study guide in Markdown: Overview, Key Concepts (with definitions), "
                "Important Terms glossary, 5 short-answer review questions, and 3 essay prompts.", ctx)


def briefing_doc(ctx):
    return _gen("briefing", "Write a briefing document in Markdown: Executive Summary, Key Themes, "
                "Key Facts & Figures, Insights/Implications, Recommended Next Steps.", ctx)


def faq(ctx):
    return _gen("faq", "Write an FAQ in Markdown with 10 questions most useful to a newcomer, "
                "each with a concise answer (bold question, answer below).", ctx)


def quiz(ctx, n=8):
    return _gen("quiz", f"Create {n} multiple-choice questions. Return JSON: "
                '{"questions":[{"question":str,"options":[4 strings],"answer_index":0-3,"explanation":str}]}',
                ctx, True)["questions"]


def flashcards(ctx, n=12):
    return _gen("flashcards", f"Create {n} flashcards. Return JSON: "
                '{"cards":[{"front":str,"back":str}]}', ctx, True)["cards"]


def mindmap(ctx):
    return _gen("mindmap", "Create a hierarchical mind map (max depth 3, 4-6 branches, short labels). "
                'Return JSON: {"title":str,"children":[{"title":str,"children":[{"title":str,"children":[]}]}]}',
                ctx, True)


def podcast_script(ctx, focus="", minutes=3):
    turns = minutes * 8
    extra = f"Focus on: {focus}" if focus else ""
    return _gen("podcast", f"Write an engaging two-host podcast conversation (hosts Alex and Sam, about {turns} turns, "
                "each turn 1-3 sentences, conversational, explain simply, no stage directions). "
                'Return JSON: {"turns":[{"speaker":"Alex"|"Sam","text":str}]}', ctx, True, extra)["turns"]


def video_script(ctx, n_slides=6, focus=""):
    extra = f"Focus on: {focus}" if focus else ""
    return _gen("video", f"Create a {n_slides}-slide explainer video. Each slide: short title, 3-4 short bullets, "
                '2-3 sentence spoken narration. Return JSON: {"slides":[{"title":str,"bullets":[str],"narration":str}]}',
                ctx, True, extra)["slides"]


def chat_answer(sources, question, history):
    hits = retrieve(sources, question)
    ctx = "\n\n".join(f"[{n}]\n{c}" for n, c in hits)
    user = f"Answer using the excerpts. Cite source names in [brackets].\n\nEXCERPTS:\n{ctx}\n\nQUESTION: {question}"
    return llm_call(SYS, user, task="chat", history=history[-6:])


# ---------------------------------------------------------------- mind map -> DOT
def mindmap_to_dot(tree: dict) -> str:
    colors = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b"]
    out = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
           'node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor="white", color="none"];',
           'edge [color="#94a3b8"];']
    cnt = [0]

    def label(s):
        return "\\n".join(textwrap.wrap(str(s).replace('"', "'"), 24)) or "-"

    def walk(node, depth, parent):
        cnt[0] += 1
        nid = f"n{cnt[0]}"
        out.append(f'{nid} [label="{label(node.get("title", ""))}", fillcolor="{colors[min(depth, 3)]}"];')
        if parent:
            out.append(f"{parent} -> {nid};")
        for c in node.get("children", []) or []:
            walk(c, depth + 1, nid)

    walk(tree, 0, None)
    out.append("}")
    return "\n".join(out)


# ---------------------------------------------------------------- audio
VOICES = {"Alex": "com", "Sam": "co.uk"}  # different accents = different "hosts"


def tts(text: str, speaker: str = "Alex") -> bytes:
    from gtts import gTTS
    buf = io.BytesIO()
    gTTS(text=text, lang="en", tld=VOICES.get(speaker, "com")).write_to_fp(buf)
    return buf.getvalue()


def make_audio_overview(turns) -> bytes:
    return b"".join(tts(t["text"], t.get("speaker", "Alex")) for t in turns if t.get("text"))


# ---------------------------------------------------------------- video
def _font(size, bold=False):
    from PIL import ImageFont
    for p in ([f"DejaVuSans{'-Bold' if bold else ''}.ttf",
               f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"]):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default(size)


def render_slide(slide: dict, idx: int, total: int):
    from PIL import Image, ImageDraw
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), "#0f172a")
    d = ImageDraw.Draw(img)
    for y in range(H):  # vertical gradient
        c = int(15 + 25 * y / H)
        d.line([(0, y), (W, y)], fill=(c, c + 8, c + 40))
    d.rectangle([0, 0, 18, H], fill="#6366f1")
    y = 70
    for line in textwrap.wrap(slide.get("title", ""), 34)[:2]:
        d.text((80, y), line, font=_font(54, True), fill="white")
        y += 70
    y += 30
    for b in slide.get("bullets", [])[:5]:
        wrapped = textwrap.wrap(str(b), 55)[:2]
        d.ellipse([80, y + 14, 94, y + 28], fill="#818cf8")
        for w in wrapped:
            d.text((115, y), w, font=_font(34), fill="#e2e8f0")
            y += 46
        y += 18
    d.text((W - 160, H - 50), f"{idx}/{total}", font=_font(24), fill="#94a3b8")
    return img


def make_video(slides, tts_fn=None) -> bytes:
    import imageio_ffmpeg
    tts_fn = tts_fn or tts
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for i, s in enumerate(slides, 1):
            png, mp3, mp4 = (os.path.join(tmp, f"{i}.{e}") for e in ("png", "mp3", "mp4"))
            render_slide(s, i, len(slides)).save(png)
            with open(mp3, "wb") as f:
                f.write(tts_fn(s.get("narration") or s.get("title", "."), "Alex"))
            subprocess.run([ff, "-y", "-loop", "1", "-i", png, "-i", mp3, "-c:v", "libx264", "-tune", "stillimage",
                            "-r", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2",
                            "-b:a", "128k", "-shortest", mp4], check=True, capture_output=True)
            clips.append(mp4)
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines(f"file '{c}'\n" for c in clips)
        out = os.path.join(tmp, "out.mp4")
        subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                        "-movflags", "+faststart", out], check=True, capture_output=True)
        return open(out, "rb").read()
