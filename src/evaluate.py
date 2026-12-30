"""Run the evaluation questions and save the sources and answers for review.

Run from the project folder:  python -m src.evaluate
Set GEMINI_API_KEY to include the language model's answers.
"""
import json
import time
from pathlib import Path

from src.rag_pipeline import LLMS, MIN_SCORE, get_key, retrieve, stream_answer

OUT = Path("results/evaluation.json")
# (question, product the sources should come from; None = the data cannot answer it)
QUESTIONS = [
    ("Why are people unhappy with Buy Now, Pay Later?", "Buy Now, Pay Later"),
    ("What happens when a customer returns something bought with Klarna or Afterpay?",
     "Buy Now, Pay Later"),
    ("Why do customers dispute credit card charges?", "Credit card"),
    ("What problems do people have with credit card late fees?", "Credit card"),
    ("What goes wrong with international money transfers?", "Money transfer"),
    ("How do scammers trick people into sending money?", "Money transfer"),
    ("Why can't customers get into or close their savings account?", "Savings account"),
    ("What do borrowers say about personal loan interest and payments?", "Personal loan"),
    ("Compare the problems with credit cards and personal loans.", "Credit card"),
    ("What is the weather in Addis Ababa today?", None),
]


def main():
    rows = []
    for question, product in QUESTIONS:
        hits = retrieve(question)  # no product filter: the search has to find the right one
        right = int((hits["product"] == product).sum()) if product else None
        enough = hits["score"].iloc[0] >= MIN_SCORE
        answer = "".join(stream_answer(question, hits)) if get_key() and enough else None
        rows.append({
            "question": question, "expected_product": product, "right_product_sources": right,
            "top_score": round(float(hits["score"].iloc[0]), 2), "answer": answer,
            "refused_as_off_topic": not bool(enough),
            "sources": hits[["complaint_id", "product", "chunk"]].to_dict("records"),
        })
        if answer:
            time.sleep(3)  # be gentle with the free service
        print(f"{right}/{len(hits)}  {rows[-1]['top_score']:.2f}  {question}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"model": LLMS[0] if get_key() else None, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
