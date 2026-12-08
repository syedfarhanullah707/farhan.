# NotebookAI — a NotebookLM-style app (Streamlit + Groq)

Chat with sources, Audio Overview, Video Overview, Study Guide, Briefing Doc, FAQ, Mind Map, Quiz, Flashcards.

## Run locally
    pip install -r requirements.txt
    cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Groq key
    streamlit run app.py

## Deploy
1. Push to GitHub (never commit secrets.toml).
2. share.streamlit.io → New app → pick repo, main file `app.py`.
3. Advanced settings → Secrets: `GROQ_API_KEY = "gsk_..."`.
