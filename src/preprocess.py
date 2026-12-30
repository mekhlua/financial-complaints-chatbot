"""Turn raw CFPB complaints into a clean file with CrediTrust's five products.

CFPB stopped publishing complaint texts in August 2026, so its own download no longer
has them. We use one part of a public CC0 copy with complaints from 2015 to early 2024.

Run from the project folder:  python -m src.preprocess
"""
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "BEE-spoke-data/consumer-finance-complaints"
RAW_FILE = "has-text/train-00000-of-00003.parquet"
OUT = Path("data/filtered_complaints.csv")

COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date",
    "Product": "raw_product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Company": "company",
    "Consumer complaint narrative": "narrative",
}
MIN_WORDS = 10

BNPL = re.compile(
    r"buy now,? pay later|\bbnpl\b|\bafterpay\b|\bklarna\b|\bsezzle\b|\bpay in (?:4|four)\b", re.I
)
BNPL_COMPANIES = re.compile(r"klarna|affirm|sezzle|afterpay|quadpay|zip co", re.I)
BOILERPLATE = re.compile(
    r"\b(?:i am|i'm) (?:writing|submitting|filing)(?: this)?(?: to (?:file|submit))?"
    r"(?: a| this)?(?: formal)? complaint(?: (?:against|about|regarding))?\b", re.I
)


def assign_product(product, sub_product, narrative, company=""):
    """Map CFPB's own product names, which changed over the years, to our five."""
    product, sub_product = str(product).lower(), str(sub_product).lower()
    is_loan = "personal loan" in product or product == "consumer loan"
    is_card = product.startswith("credit card") and "prepaid" not in sub_product \
        and "gift card" not in sub_product and "payroll" not in sub_product \
        and "government benefit" not in sub_product
    # CFPB has no BNPL product, so we look at the company and the complaint text instead.
    if (is_loan or is_card) and (
        BNPL.search(str(narrative)) or BNPL_COMPANIES.search(str(company))
    ):
        return "Buy Now, Pay Later"
    if is_card:
        return "Credit card"
    if is_loan and sub_product in {"installment loan", "personal line of credit",
                                   "personal loan", "personal installment loan"}:
        return "Personal loan"
    if sub_product == "savings account":
        return "Savings account"
    if product.startswith("money transfer") and "virtual currency" not in sub_product:
        return "Money transfer"
    return None


def clean_text(text):
    """Tidy the text but keep case and punctuation: the embedding model and readers need them."""
    text = BOILERPLATE.sub(" ", str(text))
    text = re.sub(r"\{\$([\d,.]+)\}", r"$\1", text)              # {$500.00} -> $500.00
    text = re.sub(r"\bX{2,}(?:[/\s-]+X{2,})*\b", "[hidden]", text)  # CFPB hides details as XXXX
    text = re.sub(r"(?:\[hidden\][\s/,-]*){2,}", "[hidden] ", text)
    return re.sub(r"\s+", " ", text).strip()


def filter_complaints(df):
    df = df.rename(columns=COLUMNS)
    df = df[df["narrative"].notna()].copy()
    df["product"] = [
        assign_product(*row)
        for row in zip(df["raw_product"], df["sub_product"], df["narrative"], df["company"])
    ]
    df = df[df["product"].notna()].copy()
    df["narrative"] = df["narrative"].map(clean_text)
    return df[df["narrative"].str.split().str.len() >= MIN_WORDS]


def main():
    raw = hf_hub_download(REPO, RAW_FILE, repo_type="dataset")
    df = filter_complaints(pd.read_parquet(raw, columns=list(COLUMNS)))
    df = df.drop_duplicates(subset=["narrative"])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df["product"].value_counts().to_string())
    print(df["date"].min(), "to", df["date"].max())
    print(f"Saved {len(df):,} complaints to {OUT}")


if __name__ == "__main__":
    main()
