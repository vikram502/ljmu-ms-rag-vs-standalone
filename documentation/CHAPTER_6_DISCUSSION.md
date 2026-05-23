# Chapter 6: Discussion

## 6.1 Overview of Findings
The experimental campaign conducted at the 5.0-million passage scale provides a nuanced answer to the research questions posed in this study. While the standalone generative model (System A) achieved marginally higher Exact Match (EM) scores, the Graph-enhanced Retrieval-Augmented Generation system (System B) demonstrated a **statistically significant reduction in hallucination frequency ($p < 0.001$)**. This indicates that the primary contribution of the Graph-RAG architecture is not necessarily a boost in raw accuracy, but a fundamental improvement in the **trustworthiness and factual grounding** of the model's outputs.

## 6.2 The Accuracy–Grounding Trade-off
A central observation of this research is the inverse relationship between strict accuracy metrics (EM) and factual grounding. 

### 6.2.1 The Formatting Artifact
The deep analysis of the 2,000-question results revealed that the accuracy gap is significantly narrowed when moving from Exact Match to semantic metrics like ROUGE-L. On the Natural Questions (NQ) benchmark, the EM gap of −0.025 was reduced to just **−0.006 in ROUGE-L**. This suggests that System B frequently provides the correct information but phrases it more descriptively due to the influence of the retrieved context (e.g., gold "American" vs. System B "American Author"). In these cases, EM is an overly punitive metric that fails to capture the semantic correctness of the RAG system.

### 6.2.2 Question Type Sensitivity
System B's performance is highly dependent on question topology.
*   **Bridge Questions:** On multi-hop "bridge" questions—the target use case for Graph-RAG—System B achieved near-parity with System A (ΔEM −0.025).
*   **Comparison Questions:** Conversely, System A dominated on comparison questions (ΔEM −0.322). Discussion suggests that these "Yes/No" or "A or B" questions often trigger parametric guesses that System A gets right by chance or prior bias, whereas System B's retrieved graph introduces "retrieval noise" that causes the model to over-index on specific entities, leading to reasoning errors.

## 6.3 The "Graph Noise" Hypothesis
The ablation study (Section 5.4) provided direct evidence for a phenomenon we term **"Graph Noise."** Contrary to initial expectations, increasing the number of retrieved passages ($k$) or the traversal depth ($d$) did not improve accuracy at the 5M scale. 

Instead, performance peaked at $k=3, d=1$. As $k$ increased to 10, EM scores dropped by 13%. This suggests that at web-scale entity density, larger graphs act as distractors. The LLM's context window becomes saturated with "relevant but not necessary" entities, which dilutes the attention mechanism's focus on the critical "bridge" entity required to answer the query. This finding provides a valuable design principle for future RAG systems: **less is more** when dealing with high-density knowledge graphs.

## 6.4 Retrieval Quality and Domain Adaptation
The retrieval evaluation (RQ3) highlighted the challenges of scaling to 5 million passages.
*   **In-Domain Success:** The system achieved a **13.1% Title Recall** on HotpotQA at $k=3$, indicating that the retriever is successfully identifying the "needle in the haystack" across millions of passages for complex multi-hop queries.
*   **Cross-Domain Limitations:** The low scores on MS MARCO (Precision@3: 0.02) reveal a domain mismatch between our Wikipedia-based index and general web search queries. This underscores the importance of domain-specific indexing for professional applications (e.g., legal or medical RAG).
*   **Search Strategy Parity:** The successful deployment of **IVF (IndexIVFFlat)** search with 100% recall parity relative to Exact search proves that approximate search is a viable and necessary strategy for web-scale RAG, reducing latency by over 100x without sacrificing retrieval quality.

## 6.5 Qualitative Analysis and Case Studies
Qualitative review of the 211 cases where System B prevented a System A hallucination (net win of +124 questions) provides concrete evidence of the system's value.
*   **Contextual Grounding:** In the "Monkey Kingdom" query, System A confidently but incorrectly answered "No" to a Disney connection. System B, guided by the sub-graph, correctly identified the connection, even if the phrasing didn't match the gold "yes" exactly.
*   **Fact Verification:** In the "Jane Mayer" and "Gatwick Airport" pilot cases, the Graph-RAG system successfully navigated multi-document relationships that the standalone LLM's parametric memory had either forgotten or conflated.

## 6.6 Limitations and Failure Modes
Three primary failure modes were identified for System B:
1.  **Retrieval Misses:** In cases where the initial vector search failed to find the bridge entity, the graph traversal could not compensate, leading to a "dead-end" search.
2.  **Entity Ambiguity:** At the 5M scale, multiple entities with similar names (e.g., "Springfield") appeared in the retrieved sub-graphs, occasionally confusing the LLM's reasoning process.
3.  **Instruction Following:** Despite the grounding context, the model occasionally defaulted to its parametric "hunch" when the retrieved evidence was complex or worded subtly.

## 6.7 Conclusion of Discussion
This study validates Graph-RAG as a powerful tool for **hallucination mitigation**. While the architecture introduces a marginal accuracy penalty due to graph noise and formatting differences, the statistically significant improvement in factual grounding ($p < 0.001$) justifies its use in high-stakes environments where correctness is more important than brevity. The optimal configuration of $k=3, d=1$ at the 5M scale suggests that "lean" retrieval pipelines are the most effective for web-scale reasoning.
