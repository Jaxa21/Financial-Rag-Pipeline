from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from langchain_core.embeddings import Embeddings
from typer.testing import CliRunner

from financial_rag import cli
from financial_rag.sec import SECTIONS
from tests.conftest import SAMPLE_DATA, FakeChain

runner = CliRunner()


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, embeddings: Embeddings) -> FakeChain:
    chain = FakeChain(score=0.3)
    monkeypatch.setattr(cli, "build_extraction_chain", lambda settings: chain)
    monkeypatch.setattr(cli, "get_embedding_model", lambda name: embeddings)
    return chain


def run(tmp_path: Path, *args: str) -> int:
    command = ["run", *args, "--data-dir", str(SAMPLE_DATA), "--output-dir", str(tmp_path)]
    return runner.invoke(cli.app, command).exit_code


def test_run_writes_all_tables(offline: FakeChain, tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app,
        ["run", "aapl", "msft", "--data-dir", str(SAMPLE_DATA), "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 0
    for name in ("insights", "summary", "risk_ranking", "timeseries"):
        assert (tmp_path / f"{name}.csv").exists()
    insights = pl.read_csv(tmp_path / "insights.csv")
    assert insights["ticker"].unique().to_list() == ["AAPL"]
    assert insights.height == 2
    assert "Risk ranking" in result.output


def test_default_tickers_are_used_without_arguments(offline: FakeChain, tmp_path: Path) -> None:
    assert run(tmp_path) == 0

    assert {call["ticker"] for call in offline.calls} == {"AAPL", "TSLA", "NVDA"}


def test_second_run_is_served_from_cache(offline: FakeChain, tmp_path: Path) -> None:
    run(tmp_path, "NVDA")
    run(tmp_path, "NVDA")

    assert len(offline.calls) == 2


def test_no_cache_flag_calls_the_llm_again(offline: FakeChain, tmp_path: Path) -> None:
    run(tmp_path, "NVDA", "--no-cache")
    run(tmp_path, "NVDA", "--no-cache")

    assert len(offline.calls) == 4


def test_unknown_tickers_only_is_an_error(offline: FakeChain, tmp_path: Path) -> None:
    assert run(tmp_path, "MSFT") == 1
    assert offline.calls == []


def test_missing_api_key_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert run(tmp_path, "AAPL") == 1
    assert "OPENAI_API_KEY" in caplog.text


def test_sec_source_requires_user_agent(offline: FakeChain, tmp_path: Path) -> None:
    assert run(tmp_path, "AAPL", "--source", "sec") == 1


@pytest.mark.parametrize(
    "arguments", [["run", "--source", "reddit"], ["run", "--form", "8-K"], ["eval", "--model", "x"]]
)
def test_invalid_choices_are_rejected(arguments: list[str]) -> None:
    assert runner.invoke(cli.app, arguments).exit_code == 2


def test_form_choices_match_supported_sec_sections() -> None:
    assert {str(form) for form in cli.Form} == set(SECTIONS)
