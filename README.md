# Financial RAG Pipeline

![CI](https://github.com/Jaxa21/Financial-Rag-Pipeline/actions/workflows/ci.yml/badge.svg)

Turns SEC 10-K/10-Q filings, news, earnings call excerpts into structured sentiment and risk data, available as a CLI and as a REST API. Each document is indexed in a local vector database, the most relevant passages are retrieved, and an LLM returns a strict Pydantic object. The LLM must also quote the sentence its answer is based on, and the pipeline checks that the quote really appears in the source text. The results are aggregated with Polars into per-company summaries, a risk ranking and a sentiment time series.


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

| Decision | Why |
| --- | --- |
| One extraction per document | Every row has a date and a source, so averages, rankings and time series are useful. |
| Ticker, source and date come from metadata | The LLM cannot mislabel which company or document a result belongs to. |
| No cross-company fallback | If nothing is indexed for a ticker, the pipeline reports it instead of scoring unrelated text. |
| Label derived from score | `sentiment_label` is computed from `sentiment_score` (neutral band ±0.15), so the two can never disagree. |
| Evidence quote and grounding check | A cheap, deterministic way to spot hallucinated reasoning without a second LLM call. |
| Retrieval on full filings | A 10-K Risk Factors section can exceed 100k characters. Two queries (risks and outlook) select the passages worth paying for. Short news items fit into a few chunks and are retrieved whole, which is expected. |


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

`requirements.txt` pins exact versions. To install the latest compatible versions instead, run `pip install -e ".[dev]"`. In `.env`, set `LLM_PROVIDER=google` with `GOOGLE_API_KEY` (Gemini, free tier available) or `LLM_PROVIDER=openai` with `OPENAI_API_KEY`.

Set `LLM_MODEL` to use another model. Add `SEC_USER_AGENT` if you use the SEC source. On a free tier, set `LLM_REQUESTS_PER_MINUTE` just below your limit so requests are spread out. If the quota runs out, the run stops early instead of retrying, and the next run continues from the cache. If a busy model times out, raise `LLM_TIMEOUT` (seconds, default 180). `python -m financial_rag` works the same way as the `financial-rag` command.

## Data sources

| Source | Command | Notes |
| --- | --- | --- |
| Local files | `financial-rag run --source local --data-dir sample_data` | File names follow `TICKER_YYYY-MM-DD_type.txt`; the date is optional. |
| yfinance | `financial-rag run --source yfinance --tickers AAPL MSFT --max-news 10` | Headlines and summaries, no API key needed. |
| SEC EDGAR | `financial-rag run --source sec --tickers AAPL NVDA --forms 10-K 10-Q --filings 2` | Full filings. Requires `SEC_USER_AGENT="Name email@example.com"`, as asked by the SEC. |

Use `--no-cache` to force fresh LLM calls and `-v` for debug logging.

## REST API

```bash
financial-rag serve --port 8000
```

Interactive documentation is served at `http://localhost:8000/docs`.

| Endpoint | Description |
| --- | --- |
| `GET /health` | Version, LLM provider and model, and whether the LLM is configured. |
| `POST /analyze` | Analyses one document and returns a `FinancialInsight`. |

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticker": "NVDA", "doc_type": "news", "published": "2026-08-27", "text": "Data center revenue grew strongly, but export controls continue to limit shipments to some regions."}'
```

The request body is validated with Pydantic (ticker format, text between 20 and 300,000 characters, ISO date). Each request is indexed in its own in-memory Chroma collection, which is deleted afterwards, so requests never see each other's text. The response uses the same `FinancialInsight` schema as the CLI and goes through the same retrieval, grounding check and cache. Errors map to HTTP status codes: `422` for an invalid request, `429` when the LLM quota is exhausted, `502` when the LLM provider fails and `503` when no API key is configured.

## Docker

```bash
docker compose up --build
```

This builds the image, reads `.env`, and serves the API on port 8000. The image installs the CPU-only build of PyTorch and includes the embedding model, so the container starts without downloading it. Output files and the LLM cache are stored in `./outputs` on the host. The CLI runs in the same image:

```bash
docker compose run --rm api financial-rag run --source sec --tickers AAPL NVDA TSLA
docker compose run --rm api financial-rag eval
```

The image is about 2 GB, mostly PyTorch and the transformer libraries.

## Outputs

All files are written to `outputs/`.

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

The command compares the LLM scorer (same prompt style and thresholds as the pipeline) with the [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) baseline on `eval/sentiment_eval.csv`.

**Dataset.** The bundled set has 180 synthetic sentences written for this project and labelled by a single annotator, balanced across negative, neutral and positive (60 each). Half of them are marked `easy` (clear wording) and half `hard`: results judged against expectations ("revenue fell 3%, far less than the 10% analysts expected"), negative facts behind positive words ("record revenue came entirely from price increases"), sentiment words in neutral statements ("the loss-prevention team was moved") and risk-factor boilerplate. Any CSV with `text` and `label` columns (and optionally `difficulty`) can be used instead, for example Financial PhraseBank.

**Method.**

- The LLM receives 15 sentences per request. The sentences are shuffled with a fixed seed first, so each batch mixes the classes. Without this, a batch of the sorted file would contain 15 sentences with the same label, and the model could guess from the context.
- Accuracy is reported with a 95% Wilson interval and macro-F1 with a 95% bootstrap interval (2,000 resamples).
- The two models are compared with a paired bootstrap on the same resamples. A difference counts as significant only when its 95% interval excludes zero.
- Accuracy is also broken down by difficulty.

**Results** (8 December 2026, `gemini-3.5-flash-lite` vs `ProsusAI/finbert`, n = 180, 95% intervals):

| Model | Accuracy | Macro F1 | Accuracy, easy (n = 90) | Accuracy, hard (n = 90) |
| --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 0.972 [0.937, 0.988] | 0.972 [0.945, 0.994] | 0.989 [0.940, 0.998] | 0.956 [0.891, 0.983] |
| ProsusAI/finbert | 0.717 [0.647, 0.777] | 0.718 [0.651, 0.782] | 0.922 [0.848, 0.962] | 0.511 [0.410, 0.612] |

The paired bootstrap gives a macro-F1 difference of +0.253 [0.187, 0.320] in favour of the LLM, so the gap is significant at 95%. On easy sentences the two models are close. The gap comes almost entirely from the hard ones, where FinBERT drops to about chance level: it reacts to sentiment words ("fell", "record", "loss") rather than to what the sentence means for an investor. All 5 LLM errors are neutral sentences scored as positive or negative. These numbers come from one synthetic set labelled by one person, so they show the direction and size of the gap, not a general benchmark result.

**Outputs.** `eval_summary.csv`, `eval_by_difficulty.csv`, `eval_comparison.csv` and `eval_predictions.csv` (every sentence with each model's prediction, for error analysis).

**Limitations.** The sentences are synthetic and were labelled by one person, so the labels of the hard sentences are a judgement call. The intervals describe sampling noise on this set, not how well the scores transfer to real filings.

## Deploying to Azure Container Apps

This section describes how the service would be deployed. It has not been deployed, to avoid cloud costs.

1. **Registry.** Create an Azure Container Registry and build the image there from the Dockerfile, so no local Docker is needed:
   ```bash
   az group create --name rg-financial-rag --location westeurope
   az acr create --resource-group rg-financial-rag --name <registry> --sku Basic
   az acr build --registry <registry> --image financial-rag:0.3.0 .
   ```
2. **Environment and app.** Create a Container Apps environment and the app. Pull the image with a managed identity instead of registry passwords, keep the API key as a Container Apps secret, and allow scaling to zero when idle:
   ```bash
   az containerapp env create --name env-financial-rag --resource-group rg-financial-rag --location westeurope
   az containerapp create --name financial-rag --resource-group rg-financial-rag \
     --environment env-financial-rag \
     --image <registry>.azurecr.io/financial-rag:0.3.0 \
     --registry-server <registry>.azurecr.io --registry-identity system \
     --target-port 8000 --ingress external \
     --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 3 \
     --secrets google-api-key=<key> \
     --env-vars LLM_PROVIDER=google GOOGLE_API_KEY=secretref:google-api-key LLM_REQUESTS_PER_MINUTE=12
   ```
3. **Production hardening.**
   - Store the key in Azure Key Vault and reference it from the secret.
   - Mount an Azure Files share at `/data` so the LLM cache survives restarts and is shared between replicas.
   - Add a health probe on `/health`.
   - Put the API behind authentication (Container Apps built-in auth or API Management).
   - Send logs to Log Analytics.
4. **Trade-off.** Scaling to zero keeps the bill close to nothing for a demo, but the first request after an idle period waits for the container to start and load the embedding model (roughly 10 to 30 seconds). Setting `--min-replicas 1` removes this delay at the cost of an always-on replica.

## Limitations

- SEC section extraction uses regular expressions. If a filing has an unusual layout, the pipeline falls back to the first part of the document.
- `confidence` is the model's own estimate and is currently not calibrated.
- yfinance provides headlines and short summaries, not full articles.
- The API has no authentication and processes requests synchronously, so it is meant for demos and internal use, not for public traffic.

## Roadmap

- Validate sentiment against market reactions, e.g. abnormal returns around filing dates.
- Measure retrieval quality (recall@k on labelled passages) and compare finance-specific embedding models.
- Hybrid search (BM25 plus vectors) for exact terms such as product names and regulations.
- Track prompt changes against the evaluation set.
- Add Azure OpenAI as a third provider, so the whole deployment can stay within Azure.

## License

MIT, see [LICENSE](LICENSE).
