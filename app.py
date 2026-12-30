import streamlit as st

from src.rag_pipeline import MIN_SCORE, get_key, load_store, retrieve, stream_answer

PRODUCTS = ["All products", "Credit card", "Personal loan", "Buy Now, Pay Later",
            "Savings account", "Money transfer"]
EXAMPLES = ["Why are people unhappy with Buy Now, Pay Later?",
            "What goes wrong with international money transfers?",
            "Why do customers dispute credit card charges?"]

st.set_page_config(page_title="Complaint Insights", page_icon="💬")


@st.cache_resource(show_spinner="Loading the complaints...")
def warm_up():
    return load_store()


def clear():
    st.session_state.question = ""
    st.session_state.pop("result", None)


def use_example(text):
    st.session_state.question = text


warm_up()
st.title("CrediTrust Complaint Insights")
st.write("Ask a question. The app finds matching customer complaints and summarises them.")
st.caption("Real US complaints published by the CFPB, 2015 to early 2024. "
           "CrediTrust is a fictional company used for this project.")

for column, example in zip(st.columns(3), EXAMPLES):
    column.button(example, on_click=use_example, args=(example,), width="stretch")

with st.form("ask"):
    question = st.text_input("Your question", key="question", max_chars=300)
    product = st.selectbox("Product", PRODUCTS)
    asked = st.form_submit_button("Ask", type="primary")
st.button("Clear", on_click=clear)

if asked and question.strip():
    hits = retrieve(question, product=None if product == PRODUCTS[0] else product)
    st.subheader("Answer")
    answer = None
    if hits.empty or hits["score"].iloc[0] < MIN_SCORE:
        answer = "I could not find complaints about that. Try asking about one of the products."
        hits = hits.head(0)
        st.write(answer)
    elif get_key():
        try:
            answer = st.write_stream(stream_answer(question, hits))
        except Exception as error:  # the free service can be busy: still show the sources
            print("Language model error:", type(error).__name__, error)
            st.warning("The language model is not available right now. "
                       "The matching complaints are below.")
    else:
        st.info("No language model is connected, so here are the matching complaints.")
    st.session_state.result = (answer, hits)
elif asked:
    st.warning("Type a question first.")
elif "result" in st.session_state:
    answer, hits = st.session_state.result
    st.subheader("Answer")
    st.write(answer or "The matching complaints are below.")

if "result" in st.session_state and len(st.session_state.result[1]):
    st.subheader("Sources")
    for i, row in enumerate(st.session_state.result[1].itertuples(), 1):
        with st.expander(f"[{i}] {row.product}: {row.issue}", expanded=i == 1):
            st.caption(f"{row.company} | {row.date} | complaint {row.complaint_id} "
                       f"| match {row.score:.2f}")
            st.text(row.chunk)
