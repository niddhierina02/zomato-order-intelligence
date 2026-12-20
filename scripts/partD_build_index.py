"""Part D task 2: build the retrieval index and the chunking/indexing evidence.
Run: PYTHONPATH=. python scripts/partD_build_index.py   (rebuilds chroma_store/ in one command)"""
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import retrieval as rt
from src.utils import md_table, seed_all
import pandas as pd

seed_all()
vecs = rt.EMB.embed(rt.INDEXED)
assert vecs.shape == (18, rt.EMB.dim), vecs.shape
norms = np.linalg.norm(vecs, axis=1)
assert np.abs(norms - 1).max() < 1e-6
col, _ = rt.build_index()
assert col.count() == 18
max_text = max(len(d["text"]) for d in rt.DOCS)
max_idx = max(len(d["indexed"]) for d in rt.DOCS)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = [len(splitter.split_text(d["text"])) for d in rt.DOCS]
chunks_idx = [len(splitter.split_text(d["indexed"])) for d in rt.DOCS]
assert all(c == 1 for c in chunks_text + chunks_idx)
print(f"dim {rt.EMB.dim}, max |norm-1| {np.abs(norms-1).max():.2e}, collection count {col.count()}, longest text {max_text}, longest indexed {max_idx}")

q = "How do I get my money back?"
flt = rt.dense_search(q, 3, where={"category": "RF"})
filt_tbl = pd.DataFrame([{"doc_id": i, "cosine similarity": s, "text": rt.doc_text(i)} for i, s in flt])

R = ["## 2. Retrieval index\n"]
R.append(f"Corpus: `help_center.json`, {len(rt.DOCS)} policies. Each document is indexed as the string `\"<doc_id>: <text>\"` (for example `{rt.INDEXED[15]}`), "
         "for every retriever and for the threshold guardrail, because customers quote policy ids and the id has to be searchable.\n")
R.append(f"**Embedding backend: `{rt.EMBEDDING_BACKEND}`.** No sentence-embedding model could be downloaded in the build environment, so the dense vectors are TF-IDF vectors "
         "(word level, sublinear term frequency, English stop words removed, fitted on the 18 indexed strings; documents and queries use the same fitted vectoriser). "
         "Every column that says 'dense' in this report is therefore a TF-IDF cosine retriever, not a neural one.\n")
R.append(f"Index assertions (all pass): vector dimension = {rt.EMB.dim} (the vocabulary size) for all 18 vectors; the smallest and largest vector norm differ from 1 by at most {np.abs(norms-1).max():.1e}.\n")
R.append(f"**Chunking.** The longest policy text is **{max_text}** characters; the longest indexed string `<doc_id>: <text>` is **{max_idx}** characters. "
         "A `RecursiveCharacterTextSplitter` with chunk size 300 returns exactly one chunk for all 18 documents, in both forms, so one document is one chunk. "
         "Splitting would only hurt here: each policy is one self-contained rule, and cutting it would separate a condition (for example 'above INR 3,000') from its consequence.\n")
R.append("**Chroma collection.** Persisted in `chroma_store/` (git-ignored; rebuilt by `scripts/partD_build_index.py`), created with cosine distance "
         "(`configuration={\"hnsw\": {\"space\": \"cosine\"}}`; the default would be squared Euclidean), metadata `{\"category\": <two letters after ZPOL->}`. "
         f"Chroma returns a distance, so similarity = 1 - distance. **Collection count: {col.count()}.**\n")
R.append(f"Metadata-filtered query (`where={{\"category\": \"RF\"}}`, refund policies only) for \"{q}\":\n")
R.append(md_table(filt_tbl))
open("reports/_partD_2_index.md", "w").write("\n".join(R) + "\n")
