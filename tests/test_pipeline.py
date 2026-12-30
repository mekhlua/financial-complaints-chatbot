from types import SimpleNamespace

import pandas as pd
import pytest

from src import rag_pipeline as rag
from src.build_index import CHUNK_WORDS, OVERLAP, make_chunks, split_words
from src.preprocess import assign_product, clean_text, filter_complaints
from src.rag_pipeline import MIN_SCORE, build_prompt, find_products, retrieve


@pytest.mark.parametrize("row, expected", [
    (("Credit card or prepaid card", "Store credit card", "late fee"), "Credit card"),
    (("Credit card or prepaid card", "Gift card", "x"), None),
    (("Credit card", "Store credit card", "my Klarna order"), "Buy Now, Pay Later"),
    (("Payday loan, title loan, or personal loan", "Installment loan", "x", "Affirm Holdings, Inc"),
     "Buy Now, Pay Later"),
    (("Payday loan, title loan, or personal loan", "Installment loan", "x"), "Personal loan"),
    (("Payday loan, title loan, or personal loan", "Payday loan", "x"), None),
    (("Checking or savings account", "Savings account", "x"), "Savings account"),
    (("Checking or savings account", "Checking account", "x"), None),
    (("Money transfer, virtual currency, or money service", "Virtual currency", "x"), None),
    (("Money transfers", "International money transfer", "x"), "Money transfer"),
])
def test_assign_product(row, expected):
    assert assign_product(*row) == expected


def test_clean_text():
    text = "I am writing to file a complaint about XXXX XXXX.  They took {$500.00}!"
    assert clean_text(text) == "[hidden]. They took $500.00!"


def test_filter_drops_empty_and_short_text():
    long = "They charged me a late fee twice and nobody answered the phone."
    raw = pd.DataFrame({
        "Complaint ID": [1, 2, 3], "Date received": "2023-01-01", "Product": "Credit card",
        "Sub-product": "Store credit card", "Issue": "Fees", "Company": "Bank",
        "Consumer complaint narrative": [long, None, "too short"],
    })
    assert filter_complaints(raw)["complaint_id"].tolist() == [1]


def test_split_words_keeps_every_word_and_overlaps():
    words = [str(i) for i in range(200)]
    chunks = [c.split() for c in split_words(" ".join(words))]
    assert max(map(len, chunks)) == CHUNK_WORDS
    assert chunks[0][-OVERLAP:] == chunks[1][:OVERLAP]
    assert set(sum(chunks, [])) == set(words)


def test_chunks_keep_their_source():
    df = pd.DataFrame({"complaint_id": ["7"], "product": ["Credit card"], "issue": ["Fees"],
                       "company": ["Bank"], "date": ["2023-01-01"], "narrative": ["word " * 200]})
    chunks = make_chunks(df)
    assert len(chunks) == 3 and set(chunks["complaint_id"]) == {"7"}


def test_retrieve_filters_and_returns_different_complaints():
    hits = retrieve("I was charged twice", k=5, product="Buy Now, Pay Later")
    assert len(hits) == 5
    assert set(hits["product"]) == {"Buy Now, Pay Later"}
    assert hits["complaint_id"].is_unique
    assert hits["score"].is_monotonic_decreasing


def test_prompt_numbers_the_sources():
    hits = retrieve("late fee", k=2)
    prompt = build_prompt("Why {fees}?", hits)
    assert "[1]" in prompt and "[2]" in prompt and prompt.endswith("Why {fees}?")


@pytest.mark.parametrize("question, expected", [
    ("Why are people unhappy with BNPL?", ["Buy Now, Pay Later"]),
    ("Compare credit cards and personal loans", ["Credit card", "Personal loan"]),
    ("What do scammers do?", []),
])
def test_find_products(question, expected):
    assert find_products(question) == expected


def test_question_naming_a_product_gets_that_product():
    hits = retrieve("Why are people unhappy with Buy Now, Pay Later?")
    assert set(hits["product"]) == {"Buy Now, Pay Later"}


def test_off_topic_question_scores_below_the_limit():
    assert retrieve("What is the weather in Addis Ababa today?")["score"].iloc[0] < MIN_SCORE
    assert retrieve("Why was I charged a late fee?")["score"].iloc[0] > MIN_SCORE


def test_comparison_gets_equal_sources_for_each_product():
    hits = retrieve("Compare credit cards and personal loans")
    assert hits["product"].value_counts().to_dict() == {"Credit card": 3, "Personal loan": 3}


def test_backup_model_is_used_when_the_first_one_is_busy(monkeypatch):
    used = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def chat_completion(self, messages, model, **kwargs):
            used.append(model)
            if model == rag.LLMS[0]:
                raise RuntimeError("busy")
            delta = SimpleNamespace(content="ok")
            return [SimpleNamespace(choices=[SimpleNamespace(delta=delta)])]

    monkeypatch.setattr(rag, "InferenceClient", FakeClient)
    assert list(rag.stream_answer("Why?", retrieve("late fee", k=1))) == ["ok"]
    assert used == rag.LLMS
