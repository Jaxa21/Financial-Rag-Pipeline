"""
Serce projektu: dla danego tickera pobiera najbardziej trafne chunki z bazy
wektorowej (RAG), a następnie wymusza na LLM zwrócenie ścisłego JSON-a
zgodnego ze schematem `FinancialInsight` (patrz schema.py).

Kluczowy mechanizm to `llm.with_structured_output(FinancialInsight)` -
LangChain sam zajmuje się tym, żeby model zwrócił dane pasujące do
zdefiniowanego przez nas kontraktu (Pydantic), zamiast wypracowania w prozie.
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma

from config import LLM_MODEL, LLM_TEMPERATURE, RETRIEVAL_K, OPENAI_API_KEY
from schema import FinancialInsight

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Jesteś analitykiem finansowym. Na podstawie DOSTARCZONEGO KONTEKSTU "
            "(fragmentów raportów/newsów/transkrypcji) wyciągnij ustrukturyzowaną "
            "ocenę sentymentu i kluczowego ryzyka dla podanej spółki. "
            "Opieraj się WYŁĄCZNIE na dostarczonym kontekście - jeśli czegoś "
            "brakuje, zaznacz to niską wartością confidence zamiast zmyślać.",
        ),
        (
            "human",
            "Ticker: {ticker}\n\n"
            "Kontekst wyszukany w bazie wektorowej (RAG):\n"
            "---\n{context}\n---\n\n"
            "Zwróć ustrukturyzowaną ocenę dla tego tickera.",
        ),
    ]
)


def get_llm() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise EnvironmentError(
            "Brak OPENAI_API_KEY. Ustaw go w pliku .env (patrz .env.example)."
        )
    return ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE, api_key=OPENAI_API_KEY)


def build_extraction_chain():
    """Składa: prompt -> LLM wymuszony do zwrotu obiektu FinancialInsight."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(FinancialInsight)
    return EXTRACTION_PROMPT | structured_llm


def retrieve_context_for_ticker(vectorstore: Chroma, ticker: str, k: int = RETRIEVAL_K) -> str:
    """Krok RAG: pobiera k najbardziej trafnych chunków dla danego tickera.

    Query celowo kieruje wyszukiwanie w stronę fragmentów o sentymencie,
    ryzykach i outlooku - to właśnie te fragmenty najbardziej interesują
    downstream'owy model ekstrakcji.
    """
    query = f"financial performance, risks, outlook and management commentary for {ticker}"
    results = vectorstore.similarity_search(query, k=k, filter={"ticker": ticker.upper()})
    if not results:
        # fallback: bez filtra po tickerze, gdyby metadane się nie zgadzały
        results = vectorstore.similarity_search(query, k=k)
    return "\n\n---\n\n".join(doc.page_content for doc in results)


def extract_insight_for_ticker(vectorstore: Chroma, ticker: str, chain=None) -> FinancialInsight:
    """Pełny krok RAG + structured extraction dla jednego tickera."""
    if chain is None:
        chain = build_extraction_chain()
    context = retrieve_context_for_ticker(vectorstore, ticker)
    result: FinancialInsight = chain.invoke({"ticker": ticker, "context": context})
    return result
