# Text Summarization with BART

Paste an article, get a short summary. Runs `facebook/bart-large-cnn` locally, handles text longer than the model's input limit by chunking it, and needs no API key.

**Live demo:** https://mostafa-3bdelaal-summarization-model.streamlit.app (free tier, first load can take ~30 seconds while the app wakes)

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![BART](https://img.shields.io/badge/BART--large--CNN-summarization-8A2BE2)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

## What it does

- Loads `facebook/bart-large-cnn` once and keeps it in memory with `st.cache_resource`, so the second summary is fast.
- Splits long input into **sentence-aware chunks of up to 500 words**: text is broken on `.`, `?` and `!`, then sentences are packed into chunks, so a chunk boundary never lands mid-sentence.
- Summarizes each chunk with `max_length=130`, `min_length=30`, and joins the results.
- **Summarize** and **Clear** buttons, with a spinner while the model works.

## Why chunking instead of truncation

BART accepts 1024 tokens. An article of 2,000 words would be silently cut in half, and half an article produces a summary of the wrong thing. Chunking keeps every part of the document in the output, at the cost of each chunk being summarized independently. For a long document that is the right trade: coverage over one continuous read.

## Stack

| Layer | Choice |
|---|---|
| Model | `facebook/bart-large-cnn` (seq2seq, CNN/DailyMail fine-tune) |
| Runtime | PyTorch, CPU is enough |
| UI | Streamlit |

`app.py` also sets `TRANSFORMERS_NO_TF` and `TRANSFORMERS_NO_FLAX` before importing Transformers, so the model loads through PyTorch only and does not pull TensorFlow or Flax.

## Run it

```bash
git clone https://github.com/mostafa-3bdelaal/Summarization_Model.git
cd Summarization_Model
pip install -r requirements.txt
streamlit run app.py
```

First launch downloads about 1.6 GB of weights. After that it loads from the Hugging Face cache.

`text.txt` is a sample article to paste in.

## Limitations

- Chunk summaries are concatenated, not re-summarized, so a very long document gives a series of summaries rather than one flowing paragraph.
- CPU inference takes a few seconds per chunk; a 2,000-word article means several chunks.
- BART-large-CNN is trained on news. Legal, medical and technical text summarizes less well than articles.

## Author

Mostafa Ahmed, AI engineer.
