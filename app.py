from __future__ import annotations

import streamlit as st

from search import SchemeSearch

st.set_page_config(
    page_title="YojanaLens — Scheme Search",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_engine() -> SchemeSearch:
    return SchemeSearch()


@st.cache_resource(show_spinner=False)
def get_qa_pipeline():
    from transformers import pipeline

    return pipeline(
        "question-answering",
        model="deepset/minilm-6l-uncased-squad2",
    )


st.title("YojanaLens")
st.caption(
    "Describe what you need in plain language. YojanaLens finds relevant "
    "government schemes and points you to the official portal."
)

with st.spinner("Loading the retrieval engine…"):
    engine = get_engine()

with st.sidebar:
    st.header("Search settings")
    category = st.selectbox("Category", ["All"] + engine.categories())
    state = st.selectbox("State", ["All"] + engine.states())
    top_k = st.slider("Number of matches", 1, 10, 4)
    use_qa = st.toggle("Add a short source-grounded answer", value=True)
    st.divider()
    st.caption(f"Retrieval engine: **{engine.engine}**")
    st.caption(
        "Semantic search uses SentenceTransformers + FAISS. If unavailable, "
        "the app falls back to TF-IDF."
    )
    st.divider()
    st.warning(
        "Demo dataset only. Verify eligibility, documents, and deadlines on "
        "the official portal."
    )

examples = [
    "I am a small farmer in Kerala looking for income support",
    "health insurance for a low-income family",
    "education loan for a postgraduate course",
    "loan to start a small manufacturing business",
    "scholarship for a college student",
    "housing assistance for a rural family",
]

query = st.text_input(
    "What do you need help with?",
    placeholder=examples[0],
    help="Mention your occupation, state, income context, or the kind of support you need.",
)

st.caption("Try one of these: " + " · ".join(f"“{item}”" for item in examples[:3]))

if not query.strip():
    st.info("Enter a need above to search the scheme dataset.")
    st.stop()

with st.spinner("Searching schemes…"):
    results = engine.search(
        query,
        k=top_k,
        category=category,
        state=state,
    )

if not results:
    st.warning(
        "No schemes matched those filters. Try removing the category or state "
        "filter, or describe the need differently."
    )
    st.stop()

if use_qa:
    context = "\n\n".join(
        (
            f"{item['name']}. {item['description']} "
            f"Eligibility: {item['eligibility']} "
            f"Benefits: {item['benefits']} "
            f"Documents: {item['documents']}"
        )
        for item in results[:3]
    )
    try:
        with st.spinner("Extracting a short answer from the retrieved text…"):
            qa = get_qa_pipeline()
            answer = qa(question=query, context=context)
        if answer and answer.get("answer") and float(answer.get("score", 0)) >= 0.08:
            st.markdown("### Short answer")
            st.write(answer["answer"])
            st.caption(
                "Extracted from the retrieved scheme text. "
                f"Confidence: {float(answer['score']):.0%}. "
                "This is not an official eligibility decision."
            )
        else:
            st.info(
                "The short-answer model was not confident enough. "
                "Use the matching schemes below."
            )
    except Exception as exc:  # pragma: no cover - optional model download
        st.info(
            "The short-answer model is unavailable right now. "
            "The retrieved schemes below are still usable."
        )
        with st.expander("Technical detail"):
            st.code(str(exc))

st.markdown("### Matching schemes")
for item in results:
    match_score = max(0.0, min(1.0, float(item.get("score", 0.0))))
    with st.expander(
        f"{item['name']} — {match_score:.0%} match",
        expanded=True,
    ):
        st.write(item["description"])

        left, right = st.columns(2)
        with left:
            st.markdown("**Who can apply**")
            st.write(item["eligibility"])
            st.markdown("**Benefits**")
            st.write(item["benefits"])
        with right:
            st.markdown("**Documents to check**")
            st.write(item["documents"])
            st.markdown("**How to apply**")
            st.write(item["apply"])

        st.markdown(f"[Open the official portal]({item['official_url']})")
        st.caption(
            f"Category: {item['category']}  |  Scope: {item['state']}  |  "
            f"Tags: {', '.join(item.get('tags', []))}"
        )

st.divider()
st.warning(
    "YojanaLens is a discovery tool, not an official government service. "
    "Scheme rules, income limits, and benefit amounts can change. "
    "Always verify on the official portal or at a local office."
)
