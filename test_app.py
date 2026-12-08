import json, os, subprocess, tempfile
import core, imageio_ffmpeg
from streamlit.testing.v1 import AppTest

def silent_mp3(text="", speaker="Alex"):
    p = tempfile.mktemp(suffix=".mp3")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                    "-t", "1", "-acodec", "libmp3lame", p], check=True, capture_output=True)
    return open(p, "rb").read()

def fake_llm(system, user, json_mode=False, temperature=0.4, task="", history=None):
    return {
     "study_guide": "# Guide\nbody", "briefing": "# Brief", "faq": "**Q?**\nA",
     "chat": "Answer [doc.txt]",
     "quiz": json.dumps({"questions": [{"question": "2+2?", "options": ["3","4","5","6"], "answer_index": 1, "explanation": "math"}]}),
     "flashcards": '```json\n{"cards":[{"front":"f","back":"b"}]}\n```',
     "mindmap": json.dumps({"title": "Root", "children": [{"title": "A \"x\"", "children": [{"title": "A1", "children": []}]}]}),
     "podcast": json.dumps({"turns": [{"speaker": "Alex", "text": "Hi"}, {"speaker": "Sam", "text": "Hello"}]}),
     "video": json.dumps({"slides": [{"title": "Intro to the topic", "bullets": ["one", "two long bullet " * 5], "narration": "n"}] * 3}),
    }[task]

def patch():
    core.llm_call = fake_llm; core.tts = silent_mp3

def test_units():
    patch()
    assert core.parse_json('noise {"a":1} tail') == {"a": 1}
    src = {"a": "cats purr and sleep " * 100, "b": "quantum chromodynamics gluons quarks " * 100}
    assert core.retrieve(src, "what are gluons")[0][0] == "b"
    dot = core.mindmap_to_dot(json.loads(fake_llm("", "", task="mindmap")))
    assert dot.count("->") == 2 and dot.endswith("}")
    assert core.extract_text("x.txt", b"hello") == "hello"

def test_video_and_audio():
    patch()
    sl = core.video_script("ctx")
    v = core.make_video(sl, tts_fn=silent_mp3)
    assert v[4:8] == b"ftyp" and len(v) > 5000
    assert len(core.make_audio_overview(core.podcast_script("ctx"))) > 1000

def test_ui_flow():
    patch()
    at = AppTest.from_file("app.py", default_timeout=120).run()
    assert not at.exception
    at.sidebar.text_input[0].set_value("gsk_fake").run()          # api key box
    at.sidebar.text_area[0].set_value("Some pasted text about gluons.").run()
    [b for b in at.sidebar.button if b.label == "Add text"][0].click().run()
    assert len(at.session_state["sources"]) == 1
    for label in ["Generate Study guide", "Generate Briefing doc", "Generate FAQ", "Generate mind map",
                  "Generate quiz", "Generate flashcards", "Generate audio overview", "Generate video overview"]:
        [b for b in at.button if b.label == label][0].click().run()
        assert not at.exception, label
        assert not at.error, (label, [e.value for e in at.error])
    assert set(at.session_state["out"]) >= {"study", "brief", "faq", "mind", "quiz", "cards", "audio", "video"}
    at.radio[0].set_value("4").run()
    [b for b in at.button if b.label == "Check answers"][0].click().run()
    assert at.metric[0].value == "1/1"
