from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from langchain_core.embeddings import Embeddings

from financial_rag import cli
from tests.conftest import SAMPLE_DATA, FakeChain


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, embeddings: Embeddings) -> FakeChain:
    chain = FakeChain(score=0.3)
    monkeypatch.setattr(cli, "build_extraction_chain", lambda settings: chain)
    monkeypatch.setattr(cli, "get_embedding_model", lambda name: embeddings)
    return chain


def run(tmp_path: Path, *args: str) -> int:
    return cli.main(["run", "--data-dir", str(SAMPLE_DATA), "--output-dir", str(tmp_path), *args])


def test_run_writes_all_tables(
    offline: FakeChain, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, "--tickers", "aapl", "msft") == 0

    for name in ("insights", "summary", "risk_ranking", "timeseries"):
        assert (tmp_path / f"{name}.csv").exists()
    insights = pl.read_csv(tmp_path / "insights.csv")
    assert insights["ticker"].unique().to_list() == ["AAPL"]
    assert insights.height == 2
    assert "Risk ranking" in capsys.readouterr().out


def test_second_run_is_served_from_cache(offline: FakeChain, tmp_path: Path) -> None:
    run(tmp_path, "--tickers", "NVDA")
    run(tmp_path, "--tickers", "NVDA")

    assert len(offline.calls) == 2


def test_no_cache_flag_calls_the_llm_again(offline: FakeChain, tmp_path: Path) -> None:
    run(tmp_path, "--tickers", "NVDA", "--no-cache")
    run(tmp_path, "--tickers", "NVDA", "--no-cache")

    assert len(offline.calls) == 4


def test_unknown_tickers_only_is_an_error(offline: FakeChain, tmp_path: Path) -> None:
    assert run(tmp_path, "--tickers", "MSFT") == 1
    assert offline.calls == []


def test_missing_api_key_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)

    assert run(tmp_path, "--tickers", "AAPL") == 1
    assert "OPENAI_API_KEY" in caplog.text


def test_sec_source_requires_user_agent(
    monkeypatch: pytest.MonkeyPatch, offline: FakeChain, tmp_path: Path
) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)

    assert run(tmp_path, "--source", "sec", "--tickers", "AAPL") == 1
