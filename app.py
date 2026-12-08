import os
import streamlit as st
import core

st.set_page_config(page_title="NotebookAI", page_icon="📓", layout="wide")
S = st.session_state
S.setdefault("sources", {}); S.setdefault("out", {}); S.setdefault("chat", [])

# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📓 NotebookAI")
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = None
    key = key or os.getenv("GROQ_API_KEY")
    if not key:
        key = st.text_input("Groq API key", type="password", help="Free key at console.groq.com")
    model = st.selectbox("Model", core.MODELS)
    max_chars = st.slider("Max source characters sent to the model", 8000, 60000, 24000, 2000,
                          help="Keep lower on Groq's free tier to avoid rate limits.")
    core.configure(key, model)

    st.subheader("Sources")
    files = st.file_uploader("PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    for f in files or []:
        if f.name not in S.sources:
            try:
                S.sources[f.name] = core.extract_text(f.name, f.read())
            except Exception as e:
                st.error(f"{f.name}: {e}")
    url = st.text_input("Website URL")
    if st.button("Add URL") and url:
        try:
            S.sources[url] = core.fetch_url(url)
        except Exception as e:
            st.error(f"Could not fetch: {e}")
    pasted = st.text_area("Or paste text", height=100)
    if st.button("Add text") and pasted.strip():
        S.sources[f"Pasted text {len(S.sources) + 1}"] = pasted
    for n in list(S.sources):
        c1, c2 = st.columns([5, 1])
        c1.caption(f"📄 {n[:40]} · {len(S.sources[n]):,} chars")
        if c2.button("✕", key=f"rm{n}"):
            del S.sources[n]; S.out.clear(); st.rerun()
    if st.button("Clear everything"):
        S.sources.clear(); S.out.clear(); S.chat.clear(); st.rerun()

# ------------------------------------------------------------ helpers
def ready():
    if not S.sources:
        st.info("👈 Add at least one source in the sidebar."); return False
    if not key:
        st.warning("Enter your Groq API key in the sidebar."); return False
    return True


def run(name, fn, *a, **kw):
    try:
        with st.spinner(f"Generating {name}…"):
            S.out[name] = fn(*a, **kw)
    except Exception as e:
        st.error(f"Failed: {e}")


ctx = lambda: core.build_context(S.sources, max_chars)

st.title("Your notebook")
tabs = st.tabs(["💬 Chat", "🎧 Audio", "🎬 Video", "📘 Study guide", "📝 Briefing",
                "❓ FAQ", "🧠 Mind map", "✅ Quiz", "🃏 Flashcards"])

# Chat
with tabs[0]:
    for m in S.chat:
        st.chat_message(m["role"]).write(m["content"])
    if q := st.chat_input("Ask about your sources"):
        if ready():
            st.chat_message("user").write(q)
            try:
                a = core.chat_answer(S.sources, q, S.chat)
            except Exception as e:
                a = f"⚠️ {e}"
            st.chat_message("assistant").write(a)
            S.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

# Audio
with tabs[1]:
    focus = st.text_input("Focus (optional)", key="af", placeholder="e.g. explain for beginners")
    mins = st.slider("Length (minutes, approx.)", 1, 6, 3)
    if st.button("Generate audio overview") and ready():
        def make():
            turns = core.podcast_script(ctx(), focus, mins)
            return {"turns": turns, "audio": core.make_audio_overview(turns)}
        run("audio", make)
    if "audio" in S.out:
        st.audio(S.out["audio"]["audio"], format="audio/mp3")
        st.download_button("Download MP3", S.out["audio"]["audio"], "overview.mp3", "audio/mpeg")
        with st.expander("Transcript"):
            for t in S.out["audio"]["turns"]:
                st.markdown(f"**{t['speaker']}:** {t['text']}")

# Video
with tabs[2]:
    vf = st.text_input("Focus (optional)", key="vf")
    ns = st.slider("Slides", 3, 10, 6)
    if st.button("Generate video overview") and ready():
        def make():
            sl = core.video_script(ctx(), ns, vf)
            return {"slides": sl, "video": core.make_video(sl)}
        run("video", make)
    if "video" in S.out:
        st.video(S.out["video"]["video"])
        st.download_button("Download MP4", S.out["video"]["video"], "overview.mp4", "video/mp4")

# Markdown docs
for tab, name, fn, label in [(tabs[3], "study", core.study_guide, "Study guide"),
                             (tabs[4], "brief", core.briefing_doc, "Briefing doc"),
                             (tabs[5], "faq", core.faq, "FAQ")]:
    with tab:
        if st.button(f"Generate {label}", key=f"b{name}") and ready():
            run(name, fn, ctx())
        if name in S.out:
            st.markdown(S.out[name])
            st.download_button("Download .md", S.out[name], f"{name}.md", key=f"d{name}")

# Mind map
with tabs[6]:
    if st.button("Generate mind map") and ready():
        run("mind", lambda: core.mindmap(ctx()))
    if "mind" in S.out:
        dot = core.mindmap_to_dot(S.out["mind"])
        st.graphviz_chart(dot, use_container_width=True)
        st.download_button("Download DOT", dot, "mindmap.dot")

# Quiz
with tabs[7]:
    n = st.slider("Questions", 3, 15, 8)
    if st.button("Generate quiz") and ready():
        S.pop("checked", None)
        run("quiz", core.quiz, ctx(), n)
    if "quiz" in S.out:
        for i, qz in enumerate(S.out["quiz"]):
            st.radio(f"**{i + 1}. {qz['question']}**", qz["options"], index=None, key=f"q{i}")
        if st.button("Check answers"):
            S.checked = True
        if S.get("checked"):
            score = 0
            for i, qz in enumerate(S.out["quiz"]):
                pick, right = S.get(f"q{i}"), qz["options"][qz["answer_index"]]
                ok = pick == right; score += ok
                (st.success if ok else st.error)(f"Q{i + 1}: {'Correct' if ok else 'Answer: ' + right} — {qz['explanation']}")
            st.metric("Score", f"{score}/{len(S.out['quiz'])}")

# Flashcards
with tabs[8]:
    if st.button("Generate flashcards") and ready():
        run("cards", core.flashcards, ctx())
    for c in S.out.get("cards", []):
        with st.expander(c["front"]):
            st.write(c["back"])
