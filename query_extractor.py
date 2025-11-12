"""
Query → Cause Extractor
Finds target turns based on query keywords, then traces causal paths.
"""
import pandas as pd
import networkx as nx
import json

# Keyword mappings for different query types
QUERY_KEYWORDS = {
    "escalation": ["escalate", "escalated", "escalation", "tension", "frustrated", "frustrating", 
                   "reject", "rejected", "disagree", "disagreement", "conflict", "angry", "upset",
                   "pushback", "resistance", "dismiss", "dismissed", "inappropriate", "terminated"],
    "tension": ["tension", "tense", "frustrated", "anxious", "worried", "concerned", "disagreement",
                "conflict", "pushback", "resistance", "dismiss", "accusation", "blame"],
    "conflict": ["conflict", "disagreement", "disagree", "reject", "rejected", "accusation", "blame",
                 "frustrated", "angry", "upset", "inappropriate", "blocked", "dismiss"]
}

def get_keywords_for_query(query):
    """Extract relevant keywords from query."""
    query_lower = query.lower()
    keywords = []
    
    # Check for query type
    for query_type, kw_list in QUERY_KEYWORDS.items():
        if query_type in query_lower:
            keywords.extend(kw_list)
    
    # Add common escalation words if not already included
    if not keywords:
        keywords = QUERY_KEYWORDS["escalation"]
    
    return list(set(keywords))  # Remove duplicates

def find_target_turns(df, keywords):
    """Find turns whose text contains at least one keyword."""
    df["text_lower"] = df["text"].str.lower()
    mask = df["text_lower"].str.contains("|".join(keywords), case=False, na=False)
    target_turns = df[mask].copy()
    return target_turns

def get_causal_paths(graph, target_node, max_hops=2, min_weight=0.25):
    """
    Find all causal paths leading to target node (2-hop parents).
    
    Args:
        graph: networkx.DiGraph
        target_node: target node ID
        max_hops: maximum number of hops to trace back
        min_weight: minimum edge weight to consider
    
    Returns:
        List of paths, each as (path_nodes, path_weight_sum)
    """
    paths = []
    
    # Convert target_node to appropriate type for graph lookup
    if target_node not in graph.nodes():
        # Try converting to string or int
        if isinstance(target_node, int):
            target_node = str(target_node)
        elif isinstance(target_node, str) and target_node.isdigit():
            target_node = int(target_node)
    
    if target_node not in graph.nodes():
        return paths
    
    # Get all predecessors (1-hop)
    predecessors_1 = list(graph.predecessors(target_node))
    
    for pred in predecessors_1:
        edge_data = graph.get_edge_data(pred, target_node, {})
        weight = edge_data.get("weight", 0)
        if weight is None:
            weight = 0
        
        if weight >= min_weight:
            # 1-hop path
            paths.append(([pred, target_node], weight))
            
            # 2-hop paths
            if max_hops >= 2:
                predecessors_2 = list(graph.predecessors(pred))
                for pred2 in predecessors_2:
                    edge_data2 = graph.get_edge_data(pred2, pred, {})
                    weight2 = edge_data2.get("weight", 0)
                    if weight2 is None:
                        weight2 = 0
                    
                    if weight2 >= min_weight:
                        total_weight = weight + weight2
                        paths.append(([pred2, pred, target_node], total_weight))
    
    return paths

def score_path(path, graph, df, node_mapping):
    """
    Score a causal path.
    score = path_weight_sum * (1 + num_speakers_on_path)
    """
    path_nodes, path_weight_sum = path
    
    # Get turn IDs for nodes
    turn_ids = []
    speakers = set()
    for node_id in path_nodes:
        # Handle both int and string node IDs
        node_id_val = int(node_id) if isinstance(node_id, str) and node_id.isdigit() else node_id
        mapping_row = node_mapping[node_mapping["node_id"] == node_id_val]
        if mapping_row.empty:
            # Try as string
            mapping_row = node_mapping[node_mapping["node_id"].astype(str) == str(node_id)]
        
        if not mapping_row.empty:
            turn_id = mapping_row.iloc[0]["turn_id"]
            turn_ids.append(turn_id)
            
            # Get speaker
            turn_row = df[df["turn_id"] == turn_id]
            if not turn_row.empty:
                speakers.add(turn_row.iloc[0]["speaker"])
    
    num_speakers = len(speakers)
    score = path_weight_sum * (1 + num_speakers)
    
    return score, path_nodes, turn_ids, speakers

def extract_causes(query, df, graph, node_mapping, meeting_id):
    """
    Main extraction function: query → causes.
    
    Returns:
        dict with target_turns, causes, and top_path
    """
    # Step 1: Get keywords
    keywords = get_keywords_for_query(query)
    
    # Step 2: Find target turns
    df_meeting = df[df["meeting_id"] == meeting_id].copy()
    target_turns = find_target_turns(df_meeting, keywords)
    
    if target_turns.empty:
        return {
            "target_turns": [],
            "causes": [],
            "top_path": None
        }
    
    # Step 3: For each target, find causal paths
    all_paths_scored = []
    
    for _, target_row in target_turns.iterrows():
        target_turn_id = target_row["turn_id"]
        
        # Find node ID for this turn
        mapping_row = node_mapping[node_mapping["turn_id"] == target_turn_id]
        if mapping_row.empty:
            continue
        
        target_node = mapping_row.iloc[0]["node_id"]
        # Convert to int if needed for graph lookup
        if isinstance(target_node, str) and target_node.isdigit():
            target_node = int(target_node)
        
        # Get causal paths
        paths = get_causal_paths(graph, target_node, max_hops=2, min_weight=0.25)
        
        # Score each path
        for path in paths:
            score, path_nodes, turn_ids, speakers = score_path(path, graph, df_meeting, node_mapping)
            all_paths_scored.append({
                "score": score,
                "path_nodes": path_nodes,
                "turn_ids": turn_ids,
                "speakers": speakers,
                "target_turn_id": target_turn_id,
                "target_node": target_node
            })
    
    # Step 4: Get top path
    if not all_paths_scored:
        return {
            "target_turns": target_turns[["turn_id", "speaker", "text"]].to_dict("records"),
            "causes": [],
            "top_path": None
        }
    
    top_path = max(all_paths_scored, key=lambda x: x["score"])
    
    # Extract causes (all nodes except target)
    cause_turn_ids = [tid for tid in top_path["turn_ids"] if tid != top_path["target_turn_id"]]
    causes = []
    for tid in cause_turn_ids:
        turn_row = df_meeting[df_meeting["turn_id"] == tid]
        if not turn_row.empty:
            causes.append({
                "turn_id": int(tid),
                "speaker": turn_row.iloc[0]["speaker"],
                "text": turn_row.iloc[0]["text"]
            })
    
    return {
        "target_turns": target_turns[["turn_id", "speaker", "text"]].to_dict("records"),
        "causes": causes,
        "top_path": top_path
    }

if __name__ == "__main__":
    # Test the extractor
    df = pd.read_csv("features.csv")
    graph = nx.read_graphml("mtg_001.graphml")
    node_mapping = pd.read_csv("mtg_001_node_to_turn.csv")
    
    query = "What escalations happened during the meet?"
    result = extract_causes(query, df, graph, node_mapping, "mtg_001")
    
    print(f"Query: {query}")
    print(f"Found {len(result['target_turns'])} target turns")
    print(f"Found {len(result['causes'])} causes")
    if result["top_path"]:
        print(f"Top path score: {result['top_path']['score']:.2f}")

