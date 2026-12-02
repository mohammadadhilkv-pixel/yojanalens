# YojanaLens

**Local-first semantic search and source-grounded answers over Indian government scheme information.**

YojanaLens helps a user describe a need in plain language — for example, *“I am a small farmer in Kerala looking for income support”* — and returns the most relevant schemes, eligibility notes, documents, benefits, and official application links.

The project combines:

- **SentenceTransformers** for semantic embeddings
- **FAISS** for fast similarity search
- **Hugging Face Transformers** for an optional extractive answer
- **Streamlit** for the interface
- A TF-IDF fallback so the app still works if the embedding stack is unavailable

The answer is always grounded in retrieved scheme text. The app shows the source scheme and its official portal link so the user can verify the information.

> This is a demo dataset, not an official government service. Scheme rules change. Always verify on the official portal before applying.

---

## Why this project is different

A generic chatbot can produce a confident answer that sounds right but has no source. YojanaLens is deliberately narrower:

| Design choice | Why it matters |
| --- | --- |
| Retrieval before answering | The answer is built from retrieved scheme text, not model memory |
| Source citations | Every result links to the official portal |
| Local-first | No paid API key is required |
| Category and state filters | Search can be narrowed to a context |
| Extractive QA | The short answer is a span from the source text |
| Graceful fallback | TF-IDF keeps the app usable when embeddings are unavailable |

---

## Project structure

```text
yojanalens/
├── app.py                  # Streamlit search interface
├── search.py               # Semantic + TF-IDF retrieval engine
├── data/
│   └── schemes.json        # Demo scheme dataset
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Run locally

### 1. Create an environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The first run may download the embedding model and the QA model. This requires internet access.

### 3. Run the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

---

## Query examples

```text
I am a small farmer in Kerala looking for income support
health insurance for a low-income family
education loan for a postgraduate course
loan to start a small manufacturing business
scholarship for a student from a reserved category
housing assistance for a rural family
```

---

## How retrieval works

1. Each scheme is converted into a searchable text block containing its name, category, description, eligibility, benefits, and tags.
2. The text blocks are embedded with `sentence-transformers/all-MiniLM-L6-v2`.
3. Embeddings are normalised and stored in a FAISS inner-product index.
4. A query is embedded in the same space.
5. The top matches are filtered by category and state, then returned with scores.

If SentenceTransformers or FAISS is unavailable, the app falls back to TF-IDF cosine similarity. The fallback is less semantic but keeps the project usable.

---

## How the short answer works

The app optionally passes the user question and the top retrieved scheme texts to:

```text
deepset/minilm-6l-uncased-squad2
```

This is an **extractive** QA model. It returns a span from the supplied context rather than generating new text. If the answer confidence is low, the app skips the short answer and shows the retrieved schemes instead.

This design reduces unsupported answers, but it does not eliminate errors. The source link is part of the output for a reason.

---

## Dataset format

`data/schemes.json` is a list of objects:

```json
{
  "id": "pm-kisan",
  "name": "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
  "category": "Agriculture",
  "state": "All India",
  "description": "Income support for landholding farmer families.",
  "eligibility": "Farmer families with cultivable land, subject to verification.",
  "benefits": "Income support paid in instalments.",
  "documents": "Aadhaar, land records, bank account details.",
  "apply": "Apply through the official portal or a CSC.",
  "official_url": "https://pmkisan.gov.in/",
  "tags": ["farmers", "income support", "agriculture"]
}
```

To add a scheme, append a new object with the same fields. Keep the language factual and link to the official portal.

---

## Data disclaimer

The included dataset is a small demonstration set built from public scheme information. It is not an exhaustive or real-time eligibility database.

- Rules, income limits, and benefit amounts can change.
- State-specific schemes may have additional conditions.
- A retrieval score is not an eligibility decision.
- Always check the official portal or a local office.

---

## Evaluation ideas

If you extend this project, measure:

- retrieval recall@3 on a hand-written question set
- answer accuracy against source spans
- how often the system returns an outdated scheme
- latency with and without the QA model
- failure cases where semantic similarity is misleading

Do not report accuracy numbers without a defined test set.

---

## Limitations

- The demo dataset is small.
- The QA model can return a correct-looking span from the wrong scheme.
- Scheme eligibility often depends on state, income, category, and documents that a short query cannot capture.
- Embedding models can miss local-language phrasing.
- The app does not submit applications or store personal data.

## Ethical use

Use YojanaLens for discovery and navigation. Do not present its output as an official eligibility decision or as legal advice.

---

## Roadmap

- [ ] Add Malayalam and Hindi queries
- [ ] Add a state-specific document checklist
- [ ] Add source page numbers for PDFs
- [ ] Add a retrieval evaluation notebook
- [ ] Add an admin workflow for reviewing outdated schemes

---

## License

MIT. See [LICENSE](LICENSE).
