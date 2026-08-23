# Financial RAG & Structured Sentiment Pipeline

A pipeline that ingests raw financial texts (earnings calls, news, reports), indexes them in a local vector database (RAG), and forces an LLM (GPT-4o-mini) to return structured JSON data (ticker, sentiment_score, key_risk_factor...). The results are compiled into a Polars table for downstream quantitative analysis.

## Architecture

```mermaid
flowchart LR
    A["Source Documents<br/>(earnings calls / news / reports)"] --> B["Chunking<br/>RecursiveCharacterTextSplitter"]
    B --> C["Local Embeddings<br/>sentence-transformers (free)"]
    C --> D[("ChromaDB<br/>Vector Database")]
    D -- "similarity_search(ticker)" --> E["Retrieval<br/>top-k relevant chunks"]
    E --> F["LLM: GPT-4o-mini<br/>+ with_structured_output(Pydantic)"]
    F --> G["Strict JSON:<br/>ticker, sentiment_score,<br/>key_risk_factor, confidence"]
    G --> H["Polars DataFrame<br/>aggregations, CSV"]
```

Embeddings are calculated locally (free of charge), while paid OpenAI calls are reserved exclusively for the extraction step, where model quality is critical. $5 is sufficient for thousands of such extractions.
## Struktura projektu

```
financial-rag-pipeline/
├── main.py                 # End-to-end orchestration
├── src/
│   ├── config.py           # Paths, model, chunking parameters
│   ├── schema.py           # Pydantic model enforcing structured output
│   ├── ingest.py           # Data loading (local files / yfinance)
│   ├── vectorstore.py      # Chunking + embeddings + Chroma
│   ├── extract.py          # RAG retrieval + structured extraction (LLM)
│   └── analyze.py          # Polars: DataFrame + aggregations
├── sample_data/            # Synthetic examples for testing (AAPL/TSLA/NVDA)
├── requirements.txt
├── .env.example
└── outputs/                # Stores Chroma DB and insights.csv (gitignored)
```

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env     # Paste your OPENAI_API_KEY

# Demo using provided synthetic examples
python main.py --tickers AAPL TSLA NVDA

# Or using free headlines via yfinance
python main.py --tickers AAPL TSLA NVDA --source yfinance
```

Output: A table in the console + an outputs/insights.csv file ready for further analysis (Excel, Polars, notebook, BI).

## Roadmap & Extensions

- **Real full-text news** Instead of just yfinance headlines, integrate NewsAPI, Alpha Vantage News Sentiment, or Polygon.io (which offer free tiers). Simply add a new function to  `ingest.py ` returning `list[Document]`
- **Ticker validation**: Currently, the model may make mistakes with documents lacking an explicit company symbol. This can be improved using regex post-processing.
- **Time-series history**: Save results with timestamps to build sentiment time series per company.
- **Extraction cache**: For large document volumes, save results per source to avoid paying for the same article twice.

## Note

The files in `sample_data/` are synthetic, example texts created for demo purposes (these are not real earnings call transcripts) and serve only to verify that the pipeline works without waiting for a paid news API key..

```
