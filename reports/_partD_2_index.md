## 2. Retrieval index

Corpus: `help_center.json`, 18 policies. Each document is indexed as the string `"<doc_id>: <text>"` (for example `ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.`), for every retriever and for the threshold guardrail, because customers quote policy ids and the id has to be searchable.

**Embedding backend: `tfidf-standin`.** No sentence-embedding model could be downloaded in the build environment, so the dense vectors are TF-IDF vectors (word level, sublinear term frequency, English stop words removed, fitted on the 18 indexed strings; documents and queries use the same fitted vectoriser). Every column that says 'dense' in this report is therefore a TF-IDF cosine retriever, not a neural one.

Index assertions (all pass): vector dimension = 157 (the vocabulary size) for all 18 vectors; the smallest and largest vector norm differ from 1 by at most 2.2e-16.

**Chunking.** The longest policy text is **130** characters; the longest indexed string `<doc_id>: <text>` is **142** characters. A `RecursiveCharacterTextSplitter` with chunk size 300 returns exactly one chunk for all 18 documents, in both forms, so one document is one chunk. Splitting would only hurt here: each policy is one self-contained rule, and cutting it would separate a condition (for example 'above INR 3,000') from its consequence.

**Chroma collection.** Persisted in `chroma_store/` (git-ignored; rebuilt by `scripts/partD_build_index.py`), created with cosine distance (`configuration={"hnsw": {"space": "cosine"}}`; the default would be squared Euclidean), metadata `{"category": <two letters after ZPOL->}`. Chroma returns a distance, so similarity = 1 - distance. **Collection count: 18.**

Metadata-filtered query (`where={"category": "RF"}`, refund policies only) for "How do I get my money back?":

| doc_id | cosine similarity | text |
|---|---|---|
| ZPOL-RF-01 | 0.0000 | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| ZPOL-RF-02 | 0.0000 | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-03 | 0.0000 | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
