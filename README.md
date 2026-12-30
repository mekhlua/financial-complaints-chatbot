# Financial Complaints Chatbot (RAG)

[![tests](https://github.com/mekhlua/financial-complaints-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/mekhlua/financial-complaints-chatbot/actions/workflows/tests.yml)

**[Try the live demo](https://financial-complaints.streamlit.app)**

Ask a question in plain English and get a short answer built from real customer complaints,
with the complaints shown as numbered sources.

![The app answering a question about Buy Now, Pay Later](docs/demo.png)

Built from the 10 Academy brief for CrediTrust, a fictional finance company whose product
managers read complaints by hand to spot problems.

## How it works

1. **Clean** (`src/preprocess.py`): keep complaints about five products and tidy the text.
2. **Index** (`src/build_index.py`): take up to 1,500 complaints per product, split them into
   80-word chunks that overlap by 15 words, turn each into a vector with `all-MiniLM-L6-v2`,
   and store the vectors in FAISS.
3. **Search** (`src/rag_pipeline.py`): find the 5 closest chunks, at most one per complaint.
   If the question names a product, only that product is searched. If it names several, each
   gets the same number of sources.
4. **Answer**: Gemini 3.5 Flash-Lite writes an answer using only those chunks and cites them.
   Questions that match nothing are refused before the model is called.

**Why 80 words?** The embedding model reads at most 256 tokens, and 99% of these chunks are
under 130. Equal samples per product stop credit cards, 68% of the data, from crowding out
the rest.

## A bug worth explaining

The first version kept only complaints whose product name exactly matched names like
"Personal loan". CFPB uses different names, and changed them over the years. On this data the
old filter kept 9,003 credit card complaints and 30 money transfers, and **nothing for the
other three products**. The new mapping finds all five:

| Product | Complaints |
|---|---|
| Credit card | 35,565 |
| Money transfer | 10,166 |
| Personal loan | 3,818 |
| Savings account | 2,695 |
| Buy Now, Pay Later | 363 |

CFPB has no Buy Now, Pay Later category, so those are found by company and by words in the text.

## Evaluation

Ten questions, no product chosen by hand. "Right product" counts sources about the expected
product. Quality (1 to 5) comes from reading each answer against its sources; this first pass
was done with an AI assistant. Full answers and sources are in
[`results/evaluation.json`](results/evaluation.json).

| Question | Right product | Quality | Comment |
|---|---|---|---|
| Why are people unhappy with Buy Now, Pay Later? | 5/5 | 5 | Every point is in its source |
| What happens when a customer returns something bought with Klarna or Afterpay? | 5/5 | 4 | Correct, but only covers Klarna |
| Why do customers dispute credit card charges? | 5/5 | 4 | Correct, some points overlap |
| What problems do people have with credit card late fees? | 5/5 | 5 | Specific, with amounts |
| What goes wrong with international money transfers? | 5/5 | 4 | Correct, two sources added little |
| How do scammers trick people into sending money? | 4/5 | 4 | One source was not about scammers |
| Why can't customers get into or close their savings account? | 5/5 | 4 | Correct, drifts into opening accounts |
| What do borrowers say about personal loan interest and payments? | 5/5 | 4 | Correct but thin |
| Compare the problems with credit cards and personal loans. | 3 + 3 | 2 | Vague, and misreads one fragment |
| What is the weather in Addis Ababa today? | refused | 5 | Correctly refused |

Before the search noticed product names, the first question found only 1 source in 5 about
Buy Now, Pay Later.

## Limits

- An answer rests on a few complaints. It shows what some customers said, not how common it is.
- Complaints are one-sided, unverified, from the US, and end in early 2024.
- Broad comparison questions are weak, because short chunks can lose their context.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add a free key from https://aistudio.google.com/apikey
streamlit run app.py
```

The index is included, so this is enough. Without a key, the app still shows matching complaints.

**Tests:** `pip install -r requirements-dev.txt && python -m pytest`

**Rebuild the data** (about 300 MB to download, 10 to 15 minutes on a laptop):

```bash
python -m src.preprocess
python -m src.build_index
python -m src.evaluate      # needs the key
```

## Data

CFPB [stopped publishing complaint texts](https://www.consumerfinance.gov/about-us/newsroom/the-cfpb-to-cease-discretionary-publication-of-complaint-narratives-and-visualizations/)
in August 2026. This project uses one part of a public
[CC0 copy](https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints) with
complaints from 2015 to early 2024. Private details were already removed by CFPB.

`notebooks/01_eda_and_preprocessing.ipynb` is the first version, kept for reference.
