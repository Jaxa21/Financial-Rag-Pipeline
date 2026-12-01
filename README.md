# Financial RAG Pipeline

![CI](https://github.com/Jaxa21/Financial-Rag-Pipeline/actions/workflows/ci.yml/badge.svg)

Turns financial documents (SEC 10-K/10-Q filings, news, earnings call excerpts) into structured, verifiable sentiment and risk data. Each document is indexed in a local vector database, the most relevant passages are retrieved, and an LLM returns a strict Pydantic object. The LLM must also quote the sentence its answer is based on, and the pipeline checks that the quote really appears in the source text. The results are aggregated with Polars into per-company summaries, a risk ranking and a sentiment time series.

## Highlights

- **Three data sources:** local text files, free yfinance headlines, and full SEC EDGAR filings. For filings, the Risk Factors and MD&A sections are extracted automatically.
- **Retrieval scoped to one document at a time:** results are filtered by ticker and source, and the pipeline never falls back to another company's text.
- **Structured output:** `with_structured_output` with a Pydantic schema, bounded scores, and automatic retries when validation fails.
- **Grounding check:** `evidence_grounded` shows whether the quoted evidence actually appears in the retrieved context.
- **Idempotent index:** chunk IDs are deterministic and the collection is rebuilt on every run, so repeated runs never duplicate data.
- **Two LLM providers:** OpenAI or Google Gemini (which has a free tier), switched with one setting in `.env`.
- **Low cost:** embeddings run locally, temperature is 0, and LLM answers are cached by model, prompt and context.
- **Evaluation:** a labelled sentence set with accuracy, macro-F1 and a confusion matrix, plus a FinBERT baseline.
- **Tests and CI:** 76 offline tests (no API key or network needed), ruff and GitHub Actions.

## Architecture

```mermaid
flowchart LR
    A1["Local .txt files"] --> B
    A2["yfinance news"] --> B
    A3["SEC EDGAR 10-K / 10-Q<br/>Risk Factors + MD&A"] --> B
    B["Documents<br/>ticker, source, type, date"] --> C["Chunking<br/>deterministic chunk IDs"]
    C --> D["Local embeddings<br/>sentence-transformers"]
    D --> E[("ChromaDB")]
    E -- "filter: ticker + source<br/>risk query + outlook query" --> F["Retrieved excerpts"]
    F --> G["LLM: OpenAI or Gemini<br/>structured output + cache + retries"]
    G --> H["Grounding check<br/>label derived from score"]
    H --> I["Polars<br/>insights, summary,<br/>risk ranking, time series"]
    I --> J["CSV files"]
```

## Design decisions

| Decision | Why |
| --- | --- |
| One extraction per document | Every row has a date and a source, so averages, rankings and time series are meaningful. |
| Ticker, source and date come from metadata | The LLM cannot mislabel which company or document a result belongs to. |
| No cross-company fallback | If nothing is indexed for a ticker, the pipeline reports it instead of scoring unrelated text. |
| Label derived from score | `sentiment_label` is computed from `sentiment_score` (neutral band ±0.15), so the two can never disagree. |
| Evidence quote + grounding check | A cheap, deterministic way to spot hallucinated reasoning without a second LLM call. |
| Retrieval on full filings | A 10-K Risk Factors section can exceed 100k characters. Two queries (risks, outlook) select the passages worth paying for. Short news items fit into a few chunks and are retrieved whole, which is expected. |
| Local embeddings, paid LLM only for extraction | The expensive model is used only where quality matters. Cached answers make reruns free. |

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
financial-rag run --tickers AAPL TSLA NVDA
```

`requirements.txt` pins exact versions. To install the latest compatible versions instead, run `pip install -e ".[dev]"`. In `.env`, choose the LLM provider:

| Provider | Settings in `.env` | Default model |
| --- | --- | --- |
| Google Gemini (free tier available) | `LLM_PROVIDER=google`, `GOOGLE_API_KEY=...` from [Google AI Studio](https://aistudio.google.com/apikey) | `gemini-3.5-flash-lite` |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` | `gpt-4o-mini` |

Set `LLM_MODEL` to use another model. Add `SEC_USER_AGENT` if you use the SEC source. On a free tier, set `LLM_REQUESTS_PER_MINUTE` just below your limit (for example `4` when the limit is 5) so requests are spread out. If the quota runs out, the run stops early instead of retrying, and the next run continues from the cache. If a busy model times out, raise `LLM_TIMEOUT` (seconds, default 180). `python -m financial_rag` works the same way as the `financial-rag` command.

## Data sources

| Source | Command | Notes |
| --- | --- | --- |
| Local files | `financial-rag run --source local --data-dir sample_data` | File names follow `TICKER_YYYY-MM-DD_type.txt`; the date is optional. |
| yfinance | `financial-rag run --source yfinance --tickers AAPL MSFT --max-news 10` | Headlines and summaries, no API key needed. |
| SEC EDGAR | `financial-rag run --source sec --tickers AAPL NVDA --forms 10-K 10-Q --filings 2` | Full filings. Requires `SEC_USER_AGENT="Name email@example.com"`, as asked by the SEC. |

Use `--no-cache` to force fresh LLM calls and `-v` for debug logging.

## Outputs

All files are written to `outputs/`, which is ignored by git.

| File | Content |
| --- | --- |
| `insights.csv` | One row per document: ticker, source, doc_type, published, company_name, sentiment_score, sentiment_label, key_risk_factor, evidence, evidence_grounded, confidence, n_chunks, model. |
| `summary.csv` | Per ticker: number of documents, average and confidence-weighted sentiment, min, max, average confidence, share of grounded evidence, latest document date. |
| `risk_ranking.csv` | Tickers ordered from the most negative document, with the key risk and its supporting quote. |
| `timeseries.csv` | Weekly average sentiment per ticker. |

## Example output

Run on 1 December 2026 with `financial-rag run --source sec --tickers AAPL NVDA TSLA` and `gemini-3.5-flash-lite`, using the latest 10-K filing for each company (715 indexed chunks in total):

| Ticker | 10-K filed | Sentiment | Key risk factor | Evidence grounded | Confidence |
| --- | --- | --- | --- | --- | --- |
| NVDA | 2026-02-25 | +0.6 (positive) | Shortage of infrastructure resources could impact future revenue | yes | 0.9 |
| AAPL | 2026-11-03 | -0.2 (negative) | Uncertainty or decline in global or regional economic conditions | yes | 0.8 |
| TSLA | 2026-01-29 | -0.2 (negative) | Unfavorable global market conditions and operational disruptions | yes | 0.8 |

LLM output varies between models and runs, so treat these numbers as an illustration, not a signal.

## Evaluation

```bash
financial-rag eval
financial-rag eval --models llm --dataset path/to/labelled.csv
```

This command scores `eval/sentiment_eval.csv`, a balanced set of 45 hand-written sentences labelled negative, neutral or positive. It compares the LLM scorer (same thresholds as the pipeline, 15 sentences per request so the whole set takes 3 requests) with the [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) baseline. It prints accuracy, macro-F1, per-class precision and recall, and a confusion matrix, and saves `eval_predictions.csv` and `eval_summary.csv`. Any CSV with `text` and `label` columns can be used, for example the Financial PhraseBank dataset. With only 45 sentences, the bundled set gives an indicative result, not a benchmark.

Results on the bundled set (1 December 2026):

| Model | Accuracy | Macro F1 | Errors |
| --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 0.978 | 0.978 | 1 of 45 (a neutral sentence scored as positive) |
| ProsusAI/finbert | 0.933 | 0.934 | 3 of 45 (one per class) |

The sentences were written to be fairly unambiguous, so both models score high. A harder benchmark such as Financial PhraseBank would separate them better.

## Testing

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests use deterministic fake embeddings, a fake LLM and fake HTTP sessions, so they run offline in a couple of seconds. They cover ingestion of all three sources, SEC section extraction, index idempotency, retrieval filters, grounding, caching, failure handling, the Polars aggregations, evaluation metrics and the CLI end to end.

## Project structure

```
financial-rag-pipeline/
├── src/financial_rag/
│   ├── cli.py            # run and eval commands
│   ├── config.py         # settings loaded from the environment
│   ├── schema.py         # Pydantic schemas, label thresholds
│   ├── ingest.py         # local files and yfinance news
│   ├── sec.py            # SEC EDGAR client and section extraction
│   ├── vectorstore.py    # chunking, embeddings, Chroma
│   ├── extract.py        # retrieval, structured extraction, grounding
│   ├── cache.py          # JSON cache for LLM answers
│   ├── analyze.py        # Polars aggregations
│   ├── evaluation.py     # metrics, LLM and FinBERT classifiers
│   └── llm.py            # OpenAI or Gemini chat model
├── tests/
├── eval/sentiment_eval.csv
├── sample_data/
├── .github/workflows/ci.yml
├── pyproject.toml
└── requirements.txt
```

## Limitations

- The files in `sample_data/` and `eval/` are synthetic and were written for demonstration. They are not real transcripts or articles.
- SEC section extraction uses regular expressions. If a filing has an unusual layout, the pipeline falls back to the first part of the document.
- `confidence` is the model's own estimate and is not calibrated.
- yfinance provides headlines and short summaries, not full articles.

## Roadmap

- Validate sentiment against market reactions, e.g. abnormal returns around filing dates.
- Measure retrieval quality (recall@k on labelled passages) and compare finance-specific embedding models.
- Hybrid search (BM25 plus vectors) for exact terms such as product names and regulations.
- Track prompt changes against the evaluation set.

## License

MIT, see [LICENSE](LICENSE).
