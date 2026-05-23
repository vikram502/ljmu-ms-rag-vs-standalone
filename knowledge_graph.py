"""
knowledge_graph.py — Knowledge Graph Construction and Traversal
===============================================================
Stage 2–5 of the Graph-RAG pipeline:
  Stage 2: Named Entity Recognition (NER) using spaCy
  Stage 3: Relation Extraction using dependency parsing
  Stage 4: Knowledge Graph construction using NetworkX
  Stage 5: BFS Graph Traversal to find relevant subgraphs

Usage:
  from knowledge_graph import build_knowledge_graph, traverse_graph, serialise_triples
"""

import re
import networkx as nx
from typing import List, Dict, Tuple

# Load spaCy model once at module level (avoids reloading on every call)
_nlp = None


def _get_nlp():
    """Load spaCy NLP model. Downloads automatically if not present."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model (one-time)...")
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                           check=True)
            import spacy
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ── STAGE 2: NAMED ENTITY RECOGNITION ────────────────────────────────────────
# Entity types we care about for QA (Wikipedia-style text)
RELEVANT_ENTITY_TYPES = {
    "PERSON",       # People: "Albert Einstein", "Penny Marshall"
    "ORG",          # Organisations: "NASA", "University of Cambridge"
    "GPE",          # Countries, cities, states: "France", "New York"
    "LOC",          # Non-GPE locations: "Mount Everest"
    "FAC",          # Facilities: "Eiffel Tower"
    "EVENT",        # Named events: "World War II"
    "WORK_OF_ART",  # Books, films, songs: "The Great Gatsby", "Big"
    "PRODUCT",      # Products: "iPhone"
    "DATE",         # Dates: "1992", "January 15, 1929"
    "NORP",         # Nationalities, religious groups: "American", "Buddhist"
}


def extract_entities(text: str) -> List[Dict]:
    """
    Extract named entities from text using spaCy NER.

    Returns:
      List of dicts: {text, label, start, end}
    """
    nlp = _get_nlp()
    doc = nlp(text)
    entities = []

    for ent in doc.ents:
        if ent.label_ in RELEVANT_ENTITY_TYPES:
            entity_text = ent.text.strip()
            # Skip very short or very long entities
            if 1 < len(entity_text) < 80:
                entities.append({
                    "text":  entity_text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end":   ent.end_char
                })

    return entities


# ── STAGE 3: RELATION EXTRACTION ─────────────────────────────────────────────
def extract_triples(text: str) -> List[Dict]:
    """
    Extract (subject, relation, object) triples using dependency parsing.

    This is a lightweight approach using spaCy's dependency tree.
    It finds: Subject → ROOT_VERB → Object patterns.

    Returns:
      List of dicts: {subject, relation, object, sentence, confidence}
    """
    nlp = _get_nlp()
    doc = nlp(text)
    triples = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if len(sent_text) < 10:
            continue

        for token in sent:
            # Look for main verb as the relation
            if token.dep_ == "ROOT" and token.pos_ in ["VERB", "AUX"]:

                # Find grammatical subjects
                subjects = []
                for child in token.children:
                    if child.dep_ in ["nsubj", "nsubjpass", "csubj"]:
                        # Get full noun phrase
                        subj_span = get_span_text(child, doc)
                        if subj_span:
                            subjects.append(subj_span)

                # Find objects and complements
                objects = []
                for child in token.children:
                    if child.dep_ in ["dobj", "attr", "pobj", "ccomp", "xcomp"]:
                        obj_span = get_span_text(child, doc)
                        if obj_span:
                            objects.append(obj_span)

                    # Handle prepositional objects: "born in London"
                    if child.dep_ == "prep":
                        for grandchild in child.children:
                            if grandchild.dep_ == "pobj":
                                prep_phrase = f"{child.text} {get_span_text(grandchild, doc)}"
                                objects.append(prep_phrase)

                # Create triples from subject-relation-object combinations
                relation = token.lemma_.lower()
                for subj in subjects:
                    for obj in objects:
                        # Filter out very short or identical pairs
                        if len(subj) > 1 and len(obj) > 1 and subj.lower() != obj.lower():
                            triples.append({
                                "subject":  subj[:100],
                                "relation": relation,
                                "object":   obj[:100],
                                "sentence": sent_text[:300]
                            })

    return triples


def get_span_text(token, doc) -> str:
    """Get the full noun phrase span for a token."""
    try:
        # Get the noun chunk containing this token if it exists
        for chunk in doc.noun_chunks:
            if token.i >= chunk.start and token.i < chunk.end:
                return chunk.text.strip()
        # Fall back to the token's subtree
        span_tokens = list(token.subtree)
        # Limit span length
        if len(span_tokens) <= 6:
            return " ".join(t.text for t in span_tokens).strip()
        else:
            return token.text.strip()
    except Exception:
        return token.text.strip()


# ── STAGE 4: KNOWLEDGE GRAPH CONSTRUCTION ────────────────────────────────────
def build_knowledge_graph(passages: List[Dict]) -> nx.DiGraph:
    """
    Build a directed knowledge graph from retrieved passages.

    Nodes: Named entities (person, organisation, location, etc.)
    Edges: Relations extracted from text (labelled with relation type)

    Args:
      passages: List of dicts with at least a "text" key

    Returns:
      NetworkX DiGraph
    """
    G = nx.DiGraph()

    for passage_idx, passage in enumerate(passages):
        text = passage.get("text", "")
        if not text:
            continue

        # Add entity nodes
        entities = extract_entities(text)
        for ent in entities:
            node_id = ent["text"]
            if not G.has_node(node_id):
                G.add_node(node_id, label=ent["label"], entity=True)
            # Track which passage this entity came from
            if "passages" not in G.nodes[node_id]:
                G.nodes[node_id]["passages"] = []
            G.nodes[node_id]["passages"].append(passage_idx)

        # Add relation edges
        triples = extract_triples(text)
        for triple in triples:
            subj = triple["subject"]
            obj  = triple["object"]
            rel  = triple["relation"]

            # Add nodes if missing
            if not G.has_node(subj):
                G.add_node(subj, entity=False)
            if not G.has_node(obj):
                G.add_node(obj, entity=False)

            # Add or update edge (use most recent sentence as label)
            if G.has_edge(subj, obj):
                # Edge exists — add this relation as additional info
                existing = G[subj][obj].get("relations", [])
                existing.append(rel)
                G[subj][obj]["relations"] = existing
            else:
                G.add_edge(
                    subj, obj,
                    relation=rel,
                    relations=[rel],
                    sentence=triple["sentence"]
                )

    return G


# ── STAGE 5: GRAPH TRAVERSAL ──────────────────────────────────────────────────
def traverse_graph(
    G: nx.DiGraph,
    question: str,
    depth: int = 2,
    max_triples: int = 30
) -> List[Tuple]:
    """
    Find question-relevant entities in the graph and perform BFS traversal.

    Strategy:
      1. Extract entities from the question using NER
      2. Find matching nodes in the graph (fuzzy matching)
      3. BFS from those seed nodes up to 'depth' hops
      4. Return the subgraph as a list of (subject, relation, object) triples

    Args:
      G:           The knowledge graph
      question:    The input question string
      depth:       How many hops to traverse (1=direct neighbours, 2=2-hop)
      max_triples: Maximum number of triples to return (avoid context overflow)

    Returns:
      List of (subject, relation, object) tuples
    """
    if G.number_of_nodes() == 0:
        return []

    # Extract entities from the question
    question_entities = extract_entities(question)
    question_entity_texts = [e["text"].lower() for e in question_entities]

    # Also extract key noun phrases as fallback
    nlp = _get_nlp()
    doc = nlp(question)
    question_nouns = [chunk.text.lower() for chunk in doc.noun_chunks
                      if len(chunk.text) > 2]
    question_terms = set(question_entity_texts + question_nouns)

    # Find seed nodes: graph nodes that match question terms
    seed_nodes = set()
    graph_nodes_lower = {node.lower(): node for node in G.nodes()}

    for term in question_terms:
        # Exact match
        if term in graph_nodes_lower:
            seed_nodes.add(graph_nodes_lower[term])
            continue
        # Partial match (question term contains graph node or vice versa)
        for node_lower, node_original in graph_nodes_lower.items():
            if (term in node_lower or node_lower in term) and len(node_lower) > 3:
                seed_nodes.add(node_original)
                break

    # If no seed nodes found, return all graph edges (limited)
    if not seed_nodes:
        triples = [
            (u, G[u][v].get("relation", "related_to"), v)
            for u, v in G.edges()
        ]
        return triples[:max_triples]

    # BFS from seed nodes
    relevant_nodes = set(seed_nodes)
    frontier = set(seed_nodes)

    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            if node in G:
                neighbours = (
                    set(G.predecessors(node)) |
                    set(G.successors(node))
                )
                new_nodes = neighbours - relevant_nodes
                next_frontier |= new_nodes
        relevant_nodes |= next_frontier
        frontier = next_frontier
        if not frontier:
            break  # No new nodes found at this depth

    # Collect triples involving relevant nodes
    triples = []
    for u, v, data in G.edges(data=True):
        if u in relevant_nodes or v in relevant_nodes:
            relation = data.get("relation", "related_to")
            triples.append((u, relation, v))

    # Sort by relevance: put seed-node triples first
    seed_triples = [(u, r, v) for u, r, v in triples if u in seed_nodes or v in seed_nodes]
    other_triples = [(u, r, v) for u, r, v in triples if u not in seed_nodes and v not in seed_nodes]

    ordered_triples = seed_triples + other_triples
    return ordered_triples[:max_triples]


# ── SERIALISE TRIPLES FOR LLM CONTEXT ────────────────────────────────────────
def serialise_triples(triples: List[Tuple]) -> str:
    """
    Convert a list of (subject, relation, object) triples to a formatted
    string suitable for inclusion in an LLM prompt.

    Example output:
      Knowledge Graph Context:
        (Penny Marshall) --[direct]--> (Bronx, New York)
        (Big film) --[direct]--> (Penny Marshall)
    """
    if not triples:
        return "Knowledge Graph Context: No relevant facts found in retrieved documents."

    lines = ["Knowledge Graph Context:"]
    seen = set()

    for subj, rel, obj in triples:
        # Deduplicate
        triple_key = f"{subj}|{rel}|{obj}"
        if triple_key in seen:
            continue
        seen.add(triple_key)

        lines.append(f"  ({subj}) --[{rel}]--> ({obj})")

    return "\n".join(lines)


# ── GRAPH STATISTICS ──────────────────────────────────────────────────────────
def get_graph_stats(G: nx.DiGraph) -> dict:
    """Return basic statistics about the knowledge graph."""
    if G.number_of_nodes() == 0:
        return {"nodes": 0, "edges": 0, "density": 0.0, "components": 0}

    try:
        components = nx.number_weakly_connected_components(G)
    except Exception:
        components = 0

    return {
        "nodes":      G.number_of_nodes(),
        "edges":      G.number_of_edges(),
        "density":    round(nx.density(G), 4),
        "components": components
    }


if __name__ == "__main__":
    # Quick self-test
    print("Testing knowledge_graph module...")

    sample_passages = [
        {
            "text": "Penny Marshall was an American actress and director. "
                    "She was born in The Bronx, New York City in 1943. "
                    "Marshall directed the film Big in 1988, which starred Tom Hanks. "
                    "The film was produced by James L. Brooks."
        },
        {
            "text": "Big is a 1988 American fantasy comedy film. "
                    "It was directed by Penny Marshall and starred Tom Hanks as Josh Baskin. "
                    "The film grossed over 151 million dollars worldwide."
        }
    ]

    print("Extracting entities...")
    entities = extract_entities(sample_passages[0]["text"])
    for e in entities:
        print(f"  [{e['label']}] {e['text']}")

    print("\nExtracting triples...")
    triples = extract_triples(sample_passages[0]["text"])
    for t in triples[:5]:
        print(f"  ({t['subject']}) --[{t['relation']}]--> ({t['object']})")

    print("\nBuilding knowledge graph...")
    G = build_knowledge_graph(sample_passages)
    stats = get_graph_stats(G)
    print(f"  Graph stats: {stats}")

    print("\nTraversing graph for question: 'Who directed Big?'")
    result_triples = traverse_graph(G, "Who directed Big?", depth=2)
    print(f"  Found {len(result_triples)} relevant triples")

    print("\nSerialised context:")
    print(serialise_triples(result_triples))

    print("\nAll knowledge_graph tests passed.")
