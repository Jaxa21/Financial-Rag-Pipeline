# Financial RAG Pipeline

![CI](https://github.com/Jaxa21/Financial-Rag-Pipeline/actions/workflows/ci.yml/badge.svg)

Turns SEC 10-K/10-Q filings, news and earnings call excerpts into structured sentiment and risk data, available as a CLI and as a REST API. Each document is indexed in a local vector database, the most relevant passages are retrieved, and an LLM returns a strict Pydantic object. The LLM must also quote the sentence its answer is based on, and the pipeline checks that the quote really appears in the source text. The results are aggregated with Polars into per-company summaries, a risk ranking and a sentiment time series.

## Architecture

```mermaid
flowchart LR
    A1["Local .txt files"] --> B
    A2["yfinance news"] --> B
    A3["SEC EDGAR 10-K / 10-Q<br/>Risk Factors + MD&A"] --> B
    A4["REST API<br/>POST /analyze"] --> B
    B["Documents<br/>ticker, source, type, date"] --> C["Chunking<br/>deterministic chunk IDs"]
    C --> D["Local embeddings<br/>sentence-transformers"]
    D --> E[("ChromaDB")]
    E -- "filter: ticker + source<br/>risk query + outlook query" --> F["Retrieved excerpts"]
    F --> G["LLM: OpenAI or Gemini<br/>structured output + cache + retries"]
    G --> H["Grounding check<br/>label derived from score"]
    H --> I["Polars<br/>insights, summary,<br/>risk ranking, time series"]
    I --> J["CSV files"]
    H --> K["JSON response"]
```

## Design decisions

The ticker, source and date are taken from the document metadata. If nothing is indexed for a ticker, the pipeline reports it instead of falling back to another company's text. The sentiment label is computed from the sentiment score within a neutral band of ±0.15. The model must also quote the sentence its answer is based on, and the pipeline checks that the quote really appears in the retrieved text. Finally, retrieval matters most for full filings such as a 10-K Risk Factors section can exceed 100,000 characters, so two queries, one about risks and one about the outlook, select the passages worth sending to the model. Short news items fit into a few chunks and are retrieved whole, which is expected.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
financial-rag run AAPL TSLA NVDA
```

Set `LLM_MODEL` to use another model. Add `SEC_USER_AGENT` if you use the SEC source. On a free tier, set `LLM_REQUESTS_PER_MINUTE` just below your limit so requests are spread out. Tickers are given as arguments, and options that take several values are repeated (`--form 10-K --form 10-Q`). Run `financial-rag --help` to see all options.

## Data sources

| Source | Command | Notes |
| --- | --- | --- |
| Local files | `financial-rag run --source local --data-dir sample_data` | File names follow `TICKER_YYYY-MM-DD_type.txt`; the date is optional. |
| yfinance | `financial-rag run AAPL MSFT --source yfinance --max-news 10` | Headlines and summaries, no API key needed. |
| SEC EDGAR | `financial-rag run AAPL NVDA --source sec --form 10-K --form 10-Q --filings 2` | Risk Factors and MD&A sections, fetched with [edgartools](https://github.com/dgunning/edgartools). Requires `SEC_USER_AGENT="Name email@example.com"`, as asked by the SEC. |

Use `--no-cache` to force fresh LLM calls and `-v` for debug logging.

## REST API

```bash
financial-rag serve --port 8000
```

Interactive documentation is served at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "NVDA", "doc_type": "news", "published": "2026-08-27", "text": "Data center revenue grew strongly, but export controls continue to limit shipments to some regions."}'
```

The request body is validated with Pydantic (ticker format, text between 20 and 300,000 characters, ISO date). Each request is indexed in its own in-memory Chroma collection. The response uses the same `FinancialInsight` schema as the CLI and goes through the same retrieval, grounding check and cache. Errors map to HTTP status codes: `422` for an invalid request, `429` when the LLM quota is exhausted, `502` when the LLM provider fails and `503` when no API key is configured.

## Docker

```bash
docker compose up --build
```

This builds the image, reads `.env`, and serves the API on port 8000. The image installs the CPU-only build of PyTorch and includes the embedding model, so the container starts without downloading it. Output files and the LLM cache are stored in `./outputs` on the host. The CLI runs in the same image:

```bash
docker compose run --rm api financial-rag run AAPL NVDA TSLA --source sec
docker compose run --rm api financial-rag eval
```

The image is about 2 GB, mostly PyTorch and the transformer libraries.

## Outputs

All files are written to `outputs/`.

- `insights.csv`: one row per document with ticker, source, doc_type, published, company_name, sentiment_score, sentiment_label, key_risk_factor, evidence, evidence_grounded, confidence, n_chunks and model.
- `summary.csv`: per ticker, the number of documents, average and confidence-weighted sentiment, minimum and maximum, average confidence, share of grounded evidence and the latest document date.
- `risk_ranking.csv`: tickers ordered from the most negative document, with the key risk and its supporting quote.
- `timeseries.csv`: weekly average sentiment per ticker.

## Example output

Run on 1 December 2026 with `financial-rag run AAPL NVDA TSLA --source sec` and `gemini-3.5-flash-lite`, using the latest 10-K filing for each company (715 indexed chunks in total):

| Ticker | 10-K filed | Sentiment | Key risk factor | Evidence grounded | Confidence |
| --- | --- | --- | --- | --- | --- |
| NVDA | 2026-02-25 | +0.6 (positive) | Shortage of infrastructure resources could impact future revenue | yes | 0.9 |
| AAPL | 2026-11-03 | -0.2 (negative) | Uncertainty or decline in global or regional economic conditions | yes | 0.8 |
| TSLA | 2026-01-29 | -0.2 (negative) | Unfavorable global market conditions and operational disruptions | yes | 0.8 |

LLM output varies between models and runs, so treat these numbers as an illustration, not a signal.

## Evaluation

```bash
financial-rag eval
financial-rag eval --model llm --dataset path/to/labelled.csv
```

The command compares the LLM scorer with the [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) baseline on `eval/sentiment_eval.csv`.

**Dataset.** The bundled set has 180 synthetic sentences written for this project and labelled by a single annotator, balanced across negative, neutral and positive. Half of them are marked `easy` (clear wording) and half `hard`: results judged against expectations ("revenue fell 3%, far less than the 10% analysts expected"), negative facts behind positive words ("record revenue came entirely from price increases"), sentiment words in neutral statements ("the loss-prevention team was moved") and risk-factor boilerplate. Any CSV with `text` and `label` columns (and optionally `difficulty`) can be used instead, for example Financial PhraseBank.

**Method.**

- The LLM receives 15 sentences per request. The sentences are shuffled with a fixed seed first, so each batch mixes the classes.
- Metrics are computed with scikit-learn. Accuracy is reported with a 95% Wilson interval and macro-F1 with a 95% bootstrap interval on 2,000 resamples, both computed with SciPy.
- The two models are compared with a paired bootstrap on the same resamples.
- A difference counts as significant only when its 95% interval excludes zero.
- Accuracy is broken down by difficulty.

**Results** (8 December 2026, `gemini-3.5-flash-lite` vs `ProsusAI/finbert`, n = 180, 95% intervals):

| Model | Accuracy | Macro F1 | Accuracy, easy (n = 90) | Accuracy, hard (n = 90) |
| --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 0.972 [0.937, 0.988] | 0.972 [0.945, 0.994] | 0.989 [0.940, 0.998] | 0.956 [0.891, 0.983] |
| ProsusAI/finbert | 0.717 [0.647, 0.777] | 0.718 [0.651, 0.782] | 0.922 [0.848, 0.962] | 0.511 [0.410, 0.612] |

The paired bootstrap gives a macro-F1 difference of +0.253 [0.187, 0.320] in favour of the LLM, so the gap is significant at 95%. On easy sentences the two models are close. The gap comes almost entirely from the hard ones, where FinBERT drops to about chance level. It reacts to sentiment words ("fell", "record", "loss") rather than to what the sentence means for an investor. All 5 LLM errors are neutral sentences scored as positive or negative. These numbers come from one synthetic set labelled by one person, so they show the direction and size of the gap, not a general benchmark result.

**Outputs.** `eval_summary.csv`, `eval_by_difficulty.csv`, `eval_comparison.csv` and `eval_predictions.csv` (every sentence with each model's prediction, for error analysis).

**Limitations.** The sentences are synthetic and were labelled by one person, so the labels of the hard sentences are a judgement call. The intervals describe sampling noise on this set, not how well the scores transfer to real filings.

## Roadmap

- More strict validataion sentiment against market reactions.
- Measure retrieval quality (recall@k on labelled passages) and compare finance-specific embedding models.
- Hybrid search (BM25 plus vectors) for exact terms such as product names and regulations.
- Track prompt changes against the evaluation set.
- Add Azure OpenAI as a third provider.

## License

MIT, see [LICENSE](LICENSE).
