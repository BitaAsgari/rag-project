# FAQ RAG Chatbot

A basic Retrieval-Augmented Generation (RAG) system that answers questions
using a Persian FAQ dataset. Questions are matched against the FAQ in a
vector database, and an LLM writes the answer using only the retrieved text.

## How it works

1. **Load data**: `data/faq_qa_pairs.csv` (question/answer pairs with an id and a category column). Each row is one chunk.
2. **Embed**: each question together with its answer is converted to a vector
   with `codefuse-ai/F2LLM-v2-0.6B` (Sentence-Transformers).
3. **Store**: vectors, plus the full question and answer text, go into a
   [Chroma](https://www.trychroma.com/) vector database.
4. **Retrieve**: the user's question is embedded and the 4 most similar FAQ entries are fetched.
5. **Generate**: the retrieved text and the question are sent to an LLM
   (Gemini by default, or Groq). The prompt tells the model to answer only from the given text, or say it has no information.

## Setup

Requires Python 3.11+.

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -e ".[dev]"
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey)
or [Groq](https://console.groq.com/keys) and set it as an environment variable
(never commit it):

```bash
set GEMINI_API_KEY=your-key            # Windows cmd
set GROQ_API_KEY=your-key
# $env:GEMINI_API_KEY="your-key"       # Windows PowerShell
# export GEMINI_API_KEY="your-key"     # macOS / Linux
```

## LLM providers

| `LLM_PROVIDER` | API key variable | Default model |
| --- | --- | --- |
| `gemini` (default) | `GEMINI_API_KEY` | `gemini-flash-lite-latest` |
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` |

`LLM_MODEL` overrides the provider's default model.

## Usage

```bash
python -m faq_rag build              # build the Chroma database in ./faq_db
python -m faq_rag ask                # ask questions interactively
python -m faq_rag synth              # generate synthetic test questions (SQLite)
python -m faq_rag eval               # evaluate retrieval (Hit@1, Hit@k, MRR)
python -m pytest                     # run unit tests
```

The same commands are also available as `faq-rag build`, `faq-rag ask`, and so on.

The embedding settings can be changed with the `EMBED_MODEL` and `EMBED_TEXT`
(`question` or `qa`) environment variables. Run `build` again after changing them.

## Monitoring

Each question asked with `ask` is recorded in [Langfuse](https://langfuse.com)
as one trace with its retrieval and LLM steps, latency and token usage.
Set these variables to enable it (without quotes in Windows cmd):

```bash
set LANGFUSE_PUBLIC_KEY=your-public-key
set LANGFUSE_SECRET_KEY=your-secret-key
set LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Without the keys the app still works and only logs a warning. Questions and
answers are sent to the Langfuse server.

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
The questions were generated from both the FAQ question and answer, which may
favor embedding the answer too.

## Results

Retrieval evaluation on 402 synthetic questions over 133 chunks (k = 4):

| Model | Embedded text | Hit@1 | Hit@4 | MRR@4 |
| --- | --- | --- | --- | --- |
| paraphrase-multilingual-MiniLM-L12-v2 (baseline) | question | 0.498 | 0.744 | 0.596 |
| F2LLM-v2-0.6B | question | 0.682 | 0.853 | 0.750 |
| F2LLM-v2-0.6B (default) | question + answer | 0.831 | 0.953 | 0.883 |

With the default setting the correct chunk is first for about 83% of the
questions and in the top 4 for about 95%. Some very short keyword-style
queries are still missed.

### Retrieval modes

Set `RETRIEVAL_MODE` to `vector` (default), `bm25` or `hybrid`.

| Mode | Hit@1 | Hit@4 | MRR@4 |
| --- | --- | --- | --- |
| vector | 0.831 | 0.953 | 0.883 |
| bm25 | 0.542 | 0.791 | 0.645 |
| hybrid (RRF, equal weights) | 0.729 | 0.935 | 0.816 |

Hybrid search did not improve over vector search on this test set, so vector stays the default.

## Answer evaluation (RAGAS)

```bash
pip install -e ".[eval]"
faq-rag eval-gen --n 15
```

Gemini (`gemini-flash-lite-latest`) writes the answers and Groq
(`openai/gpt-oss-120b`) judges them. Scores are saved to `generation_eval.csv`.

| Questions | Faithfulness | Answer relevancy |
| --- | --- | --- |
| all 17 scored | 0.848 | 0.610 |
| 15 that were answered | about 0.96 | about 0.69 |

20 questions were sampled; 3 were skipped (connection error, judge output
limit, Groq daily rate limit). The two zero scores are very short queries that
got a "no information" reply. The sample is small, so treat the numbers as
indicative.


## Project structure

```
faq_rag/
├── cli.py            # commands: build, ask, synth, eval, eval-gen
├── config.py         # paths, model names and LLM providers
├── data.py           # load and normalize the FAQ
├── pipeline.py       # retrieval + answer, traced with Langfuse
├── retrieval/        # Chroma store, BM25 and hybrid search
├── generation/       # LLM client and answer prompt
└── evaluation/       # synthetic QA generation and metrics
data/                 # FAQ CSV and the synthetic test set
tests/
pyproject.toml
```

## Notes and limitations

- Persian text is normalized (Arabic ي/ك are converted to Persian ی/ک, broken half-spaces are fixed) and the "پاسخ:" prefix is removed.
- Questions outside the FAQ should get "no information" as the answer.