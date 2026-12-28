# FAQ RAG Chatbot

A basic Retrieval-Augmented Generation (RAG) system that answers questions
using a Persian FAQ dataset. Questions are matched against the FAQ in a
vector database, and an LLM writes the answer using only the retrieved text.

## How it works

1. **Load data**: `data/faq_qa_pairs.csv` (question/answer pairs with a category column). Each row is one chunk.
2. **Embed**: the questions are converted to vectors with the multilingual
   model `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-Transformers).
3. **Store**: vectors, plus the full question and answer text, go into a
   [Chroma](https://www.trychroma.com/) vector database.
4. **Retrieve**: the user's question is embedded and the 4 most similar FAQ entries are fetched.
5. **Generate**: the retrieved text and the question are sent to Gemini
   (`gemini-flash-lite-latest`, free tier via Google AI Studio). The prompt tells the model to answer only from the given text, or say it has no information.

## Setup

Requires Python 3.9+.

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey)
and set it as an environment variable (never commit it):

```bash
set GEMINI_API_KEY=your-key            # Windows cmd
# $env:GEMINI_API_KEY="your-key"       # Windows PowerShell
# export GEMINI_API_KEY="your-key"     # macOS / Linux
```

## Usage

```bash
python -m faq_rag build              # build the Chroma database in ./faq_db
python -m faq_rag ask                # ask questions interactively
python -m faq_rag synth              # generate synthetic test questions (SQLite)
python -m faq_rag eval               # evaluate retrieval (Hit@1, Hit@k, MRR)
python -m pytest                     # run unit tests
```

After `pip install -e .` the same commands are also available as `faq-rag build`, `faq-rag ask`, and so on.

## Evaluation

The system is evaluated on a synthetic test set:

1. For each FAQ chunk, the LLM writes several new questions (different styles
   and wording from the original) and a short reference answer.
2. Each question is stored in SQLite (`data/synthetic_qa.db`) together with the
   id of the chunk it came from.
3. Every question is sent to the retriever, and we check whether the source
   chunk is returned.

Retrieval metrics:

- **Hit@1**: the correct chunk is the first result.
- **Hit@k**: the correct chunk is among the top k results (with one correct chunk per question this equals recall@k).
- **MRR**: mean of 1/rank of the correct chunk.

Limitations: synthetic questions tend to be cleaner and easier than real user
questions, and near-duplicate FAQ entries can make a "wrong" chunk actually correct.

## Baseline results

Retrieval evaluation on the synthetic test set (`python -m faq_rag eval`):

| Setting | Value |
| --- | --- |
| Embedding model | paraphrase-multilingual-MiniLM-L12-v2 (questions only) |
| Chunks | 133 |
| Test questions | 402 |
| k | 4 |

| Metric | Score |
| --- | --- |
| Hit@1 | 0.498 |
| Hit@4 | 0.744 |
| MRR@4 | 0.596 |

Observations: the correct chunk is first for about half of the questions and
in the top 4 for about three quarters. Some misses are very short keyword-style
queries (e.g. a two-word system name).


## Project structure

```
faq_rag/
├── cli.py            # commands: build, ask, synth, eval
├── config.py         # paths and model names
├── data.py           # load and normalize the FAQ
├── retrieval/        # embedding and Chroma store
├── generation/       # Gemini client and answer prompt
└── evaluation/       # synthetic QA generation and metrics
data/                 # FAQ CSV and the synthetic test set
tests/
pyproject.toml
```

## Notes and limitations

- Persian text is normalized (Arabic ي/ك are converted to Persian ی/ک) and the "پاسخ:" prefix is removed.
- Only the questions are embedded, because the embedding model truncates long inputs. The full answer is stored alongside and passed to the LLM.
  A question whose key terms appear only in an answer text may not be retrieved.
- Questions outside the FAQ should get "no information" as the answer.