# Chapter 7: Conclusion and Future Work

## 7.1 Summary of the Study
This research presented a rigorous, same-backbone empirical comparison between a standalone large language model (System A) and a Graph-enhanced Retrieval-Augmented Generation system (System B). By scaling the experimental corpus to 5.0 million passages and conducting a 2,000-question evaluation, this study addressed a critical gap in the literature regarding the performance of RAG architectures at web-scale.

## 7.2 Key Findings and Contributions
The study yielded three primary contributions to the field of natural language processing:

1.  **Hallucination Mitigation is the Primary Value of RAG:** The study provided statistical proof ($p < 0.001$) that Graph-RAG significantly reduces the frequency of factual hallucinations compared to standalone models. While the standalone model achieved slightly higher Exact Match (EM) scores, System B proved more trustworthy, preventing 2.4x more hallucinations than it introduced.
2.  **The "Graph Noise" Phenomenon:** Through an extensive ablation study, this research identified that increasing retrieval volume ($k$) or graph depth ($d$) leads to performance degradation at web-scale. For local models (Llama 3.1-8B), the optimal threshold was extremely strict ($k=3, d=1$). When evaluated with a more capable commercial model (OpenAI GPT-4o-mini), the system could successfully navigate larger graphs ($k=5$), proving that stronger reasoning capabilities help filter "Graph Noise" but do not eliminate the phenomenon entirely.
3.  **The "Smart LLM" Paradox:** The OpenAI evaluation revealed that as models become vastly more knowledgeable (e.g., GPT-4o-mini), the strict constraints of a retrieved Knowledge Graph can sometimes artificially limit the model's accuracy compared to its standalone parametric knowledge. However, even in these cases, Graph-RAG remains essential for deterministic hallucination mitigation.
4.  **Metric Sensitivity at Scale:** The study demonstrated that traditional QA metrics like Exact Match are overly punitive for RAG systems. When evaluated using ROUGE-L, the performance gap between standalone and RAG systems nearly disappeared, proving that RAG provides correct information with different linguistic surface forms.

## 7.3 Limitations
*   **Model Reasoning Bottleneck:** While the initial use of an 8B-parameter model (Llama 3.1) limited reasoning over complex graphs, the subsequent OpenAI GPT-4o-mini evaluation confirmed that stronger models are still susceptible to "Graph Noise" at $k=10$, indicating a fundamental limitation in current LLM attention mechanisms over dense factual structures.
*   **Domain Specificity:** The system's performance on MS MARCO was limited by the domain mismatch between the Wikipedia index and web queries, highlighting the need for corpus-specific retrieval tuning.
*   **Static Retrieval:** The fixed $k$ retrieval strategy occasionally introduced noise for simple questions where parametric knowledge was sufficient, and lacked depth for extremely complex queries.

## 7.4 Future Research Directions
Based on the findings of this study, several avenues for future work are proposed:

1.  **Scaling the Generator:** The OpenAI evaluation partially confirmed the hypothesis that larger models (GPT-4o-mini) can navigate larger graphs ($k=5$ vs $k=3$). Future research should push this further with frontier reasoning models (e.g., OpenAI o1, Claude 3.5 Sonnet) to determine if the "Graph Noise" ceiling can be completely broken.
2.  **Adaptive Retrieval Strategies:** Developing a "router" mechanism that determines whether to use retrieval based on the model's self-reported confidence could eliminate the retrieval noise penalty observed in comparison-type questions.
3.  **Hybrid Graph-Vector Retrieval:** Integrating structured graph traversal with flat vector search in a reranking pipeline may provide the "best of both worlds"—the precision of graphs for bridge questions and the broad recall of vectors for single-hop queries.
4.  **End-to-End KG Optimization:** While this study used a frozen KG, future work could explore dynamic graph construction where the KG schema is optimized specifically for the target benchmark’s reasoning patterns.

## 7.5 Final Conclusion
In conclusion, this thesis proves that Graph-RAG is a robust and necessary architecture for enhancing the factual grounding of generative AI at scale. While it introduces a marginal accuracy trade-off due to retrieval noise, its ability to significantly reduce hallucinations makes it an essential component for deploying LLMs in high-stakes, knowledge-intensive domains. This research provides a foundational dataset and scaling analysis that can guide the design of the next generation of trustworthy AI systems.
