# GEO Decision Support System

More customers now ask AI assistants such as ChatGPT, Gemini, Claude and Perplexity for recommendations before they open a search engine. **Generative Engine Optimization (GEO)** means making a business more likely to show up in those answers.

This Streamlit app shows a business whether AI assistants mention it, how it compares with its competitors, and which changes to its website would raise its chances.

Built as a Final Year Project for a B.Sc. in Computer Science (Artificial Intelligence).

## Features

- **GEO Score (0–100)**: a transparent score built from five weighted parts: content volume, keyword coverage, keyword density, content structure, and competitive edge. It has five categories, from *Poor* to *Excellent*.
- **Mention detection across AI platforms**: sends realistic customer queries to every configured LLM and checks whether the business is named, with repeated sampling to measure how stable the answers are.
- **Competitor comparison**: benchmarks the business against a curated pool of real competitors in its sector, or against competitors the user lists.
- **Ranked recommendations**: suggests changes, sorted by their estimated effect on the score.
- **What-if simulator**: change content features and see how the score responds.
- **Explainability**: shows every component score and its weight, with a plain-language meaning.
- **History**: saves every analysis run so progress can be tracked over time.
- **PDF reports**: downloadable reports for sharing.
- **Accounts**: email and password sign-up, with passwords hashed using PBKDF2. Each user manages their own businesses.

## How it works

```
Business URL + sector + keywords
        │
        ├─ Scrape business and competitor pages
        ├─ Feature extraction
        │    ├─ TF-IDF keyword relevance (fit per business)
        │    ├─ Zero-shot NLI classification (transformers)
        │    ├─ Sentence-transformer semantic similarity
        │    └─ Readability and structure metrics (textstat)
        ├─ Weighted GEO Score + category
        ├─ Multi-platform LLM mention checks (async, repeated sampling)
        └─ Qualitative analysis + uplift-ranked recommendations
                │
                └─ Saved to SQLite → Streamlit UI and PDF report
```

The score uses fixed, documented weights rather than a black-box model. An optional ML pipeline (`ml/`) collects labeled examples of real AI-assistant mentions and trains a logistic regression model to check those weights against observed outcomes.

## Tech stack

Python · Streamlit · scikit-learn · Hugging Face Transformers · sentence-transformers · PyTorch · SQLAlchemy (SQLite) · BeautifulSoup · ReportLab · Google Gemini, OpenAI, Anthropic, Perplexity and Groq APIs

## Getting started

### Requirements

- Python 3.12
- An API key for at least one LLM provider. A free Gemini key is enough.

### Install

```bash
git clone https://github.com/subz005/geo-dss.git
cd geo-dss
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure API keys

Copy `.env.example` to `.env` and fill in the keys you have:

```env
GEMINI_API_KEY=your-key-here
# Optional: each key you add switches on another platform automatically
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
PERPLEXITY_API_KEY=
GROQ_API_KEY=
```

The first configured provider, in the order Gemini, OpenAI, Anthropic, Perplexity, Groq, writes the qualitative analysis. Every configured provider is used for mention detection.

### Run

```bash
streamlit run app/main.py
```

Open http://localhost:8501, create an account, add your business, and run an analysis. The SQLite database (`geo_dss.db`) is created automatically on first run. The first analysis downloads the transformer models, which takes a few minutes.

If the business's own page can't be read, the app says so and saves nothing. Scraped pages are kept for one day, then fetched again. Addresses on a private network are refused.

## Project structure

```
app/        Streamlit pages: analysis, simulator, history, business setup, auth, reports
pipeline/   Scraping, feature extraction, scoring, explainability, LLM clients, uplift ranking
db/         SQLAlchemy models and session setup
ml/         Training-data collection and model training
reports/    PDF report generation
scripts/    Command-line entry points for data collection and training
data/       Competitor pools and query templates
tests/      pytest suite
```

## Tests

```bash
pytest                  # fast unit tests (default)
pytest -m integration   # also downloads ML models and uses the network
```

## Optional: retrain the validation model

```bash
python scripts/run_data_collection.py   # queries LLMs and labels whether businesses are mentioned
python scripts/run_training.py          # trains the model and compares learned vs. assigned weights
```

Data collection uses your API quota. It skips examples already collected, so you can resume it after hitting a rate limit.
