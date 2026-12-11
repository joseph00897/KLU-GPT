# KLU-GPT
## Retrieval-Augmented University Knowledge Assistant

**Student:** ____________________  
**Roll number:** ____________________  
**Course / section:** ____________________

### Abstract
The goal is to develop a question-answering chatbot restricted to a supplied dataset. KLU-GPT uses curated public university FAQs and a retrieval-augmented generation pipeline. It retrieves relevant FAQ records using sentence embeddings and FAISS, supplies only retrieved context to an open-weight LLM through Groq, and validates its output against the selected record. Answers show their source and unsupported questions receive a fixed refusal.

### Methodology
1. Read the CSV/JSON dataset with Pandas; remove blank and duplicate records.
2. Form one document per FAQ by combining question and answer.
3. Encode documents and questions using all-MiniLM-L6-v2.
4. Store normalized document vectors in a FAISS IndexFlatIP index.
5. Retrieve top-k records and remove candidates below the similarity threshold.
6. Ask the Groq-hosted model to return a source ID and the exact answer from a retrieved record, or refuse.
7. Validate the JSON and answer against retrieved records. Show only validated answers or a refusal.
8. Display results, source citations, scores and conversation history using Streamlit.

**Architecture:** Dataset → cleaning → text chunks → embeddings → vector index; user question → query embedding → vector search → relevant records → context-constrained LLM → validation → Streamlit.

### Grounding policy
Answer using only the retrieved context. If the context does not contain the answer, say: “I could not find this information in the provided dataset.” Do not invent facts. The output validator provides an additional extractive constraint, although record selection and retrieval relevance still need testing.

### Results
The supplied dataset has 28 rows and five categories. The separate offline preview was tested without a hosted model. All 8 unit-test groups passed, including all 28 exact FAQ questions. On 19 evaluation cases, the preview correctly handled all 10 factual cases and all 5 unsupported cases, and refused the 4 paraphrases by design (15/19 correct). The CSV report contains the actual per-case outcomes. Three browser screenshots show the offline interface and actual preview responses.

**Full RAG status:** Source implementation is provided; live sentence embedding, FAISS, Groq and Streamlit execution have not been verified because dependencies could not be installed and an API key was unavailable in the development environment. Complete live tests and replace/add screenshots using the README before claiming end-to-end completion. No live results are fabricated.

### Conclusion
The project provides a dataset-specific chatbot design with strict source validation and a working exact-match offline preview. The full semantic mode is intended to support paraphrased questions after live setup and evaluation. Future extensions include multi-record synthesis, richer evaluation metrics and a larger verified dataset.
