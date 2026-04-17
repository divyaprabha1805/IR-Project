import networkx as nx
from streamlit_agraph import agraph, Node, Edge, Config

def build_knowledge_graph(question_entities, retrieved_passages):
    """
    Builds a proper networkx graph linking the question concepts
    to the retrieved knowledge pieces for beautiful visualization.
    """
    nodes = []
    edges = []
    
    # Central node
    nodes.append(Node(id="Query", label="Extracted Query", size=25, color="#F15A24"))
    
    for i, entity in enumerate(question_entities):
        nodes.append(Node(id=entity, label=entity, size=15, color="#29B6F6"))
        edges.append(Edge(source="Query", target=entity, label="contains"))
        
    has_relevant_passages = False
    for i, passage in enumerate(retrieved_passages):
        passage_node = f"Fact_{i+1}"
        short_label = passage[:30] + "..."
        
        # Link to all entities if mentioned
        linked = False
        for entity in question_entities:
            # simple sub-string check for basic semantic overlap
            if entity.lower()[:-1] in passage.lower():  
                edges.append(Edge(source=entity, target=passage_node, label="related fact"))
                linked = True
                
        # Only add the passage node if it has a direct relation to an extracted visual query entity
        if linked:
            nodes.append(Node(id=passage_node, label=short_label, size=20, color="#66BB6A", title=passage))
            has_relevant_passages = True

    if not has_relevant_passages:
        # Provide an introspective node explaining that visual reasoning is overriding external knowledge
        nodes.append(Node(id="Visual Override", label="No Direct External Matches\nRelying on Visual Context", size=25, color="#E57373"))
        edges.append(Edge(source="Query", target="Visual Override", label="fallback"))

    config = Config(
        width=700,
        height=400,
        directed=True,
        physics=True,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#F7A072",
        collapsible=True,
        node={'labelProperty': 'label'},
        link={'labelProperty': 'label', 'renderLabel': True}
    )
    
    return nodes, edges, config

def render_graph_ui(question_entities, retrieved_passages):
    nodes, edges, config = build_knowledge_graph(question_entities, retrieved_passages)
    if not nodes:
        return None
    return agraph(nodes=nodes, edges=edges, config=config)
