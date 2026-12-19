# FAQ RAG Chatbot

A basic Retrieval-Augmented Generation (RAG) system that answers questions
using a Persian FAQ dataset. Questions are matched against the FAQ in a
vector database, and an LLM writes the answer using only the retrieved text.

## How it works

1. **Load data**: `faq_qa_pairs.csv` (question/answer pairs, with a category column). Each row is one chunk.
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

```powershell
$env:GEMINI_API_KEY="your-key"     # Windows PowerShell
# export GEMINI_API_KEY="your-key" # macOS / Linux
```

## Usage

```bash
python build_db.py   # run once: builds the Chroma database in ./faq_db
python ask.py        # interactive question answering (type "exit" to quit)
```

## Project structure

```
build_db.py          # cleans the data, embeds questions, builds the vector DB
ask.py               # retrieval + LLM answer loop
faq_qa_pairs.csv     # the FAQ data
requirements.txt     # dependencies
```

## Notes and limitations

- Persian text is normalized (Arabic ي/ك are converted to Persian ی/ک) and the "پاسخ:" prefix is removed.
- Only the questions are embedded, because the embedding model truncates long inputs. The full answer is stored alongside and passed to the LLM.
  A question whose key terms appear only in an answer text may not be retrieved.
- Questions outside the FAQ should get "no information" as the answer.

## Planned improvements

- Split the code into modules and add configuration.
- Add tests.
- Compare semantic search, BM25 and hybrid search, and evaluate retrieval.
- Add logging of queries and retrieved results.