"""
Main pipeline that processes a meeting transcript and query to produce explanations.
"""
import json
import pandas as pd
import networkx as nx
from feature_extraction import extract_features
from causal_graph import build_causal_graph, create_node_mapping, save_graph
from query_extractor import extract_causes
from explanation_generator import generate_explanation
import os

def process_meeting(transcript_file, query, meeting_id=None):
    """
    Process a meeting transcript and query to generate explanation.
    
    Args:
        transcript_file: Path to JSONL file with meeting transcript
        query: Query string (e.g., "What escalations happened during the meet?")
        meeting_id: Optional meeting ID to process (if None, processes first meeting)
    
    Returns:
        dict: JSON result with query, explanation, evidence, confidence
    """
    # Step 1: Extract features
    print("Extracting features...")
    df = extract_features(transcript_file)
    
    # Step 2: Determine meeting ID
    if meeting_id is None:
        meeting_id = df["meeting_id"].iloc[0]
    
    # Step 3: Build causal graph (or load if exists)
    graph_file = f"{meeting_id}.graphml"
    node_mapping_file = f"{meeting_id}_node_to_turn.csv"
    
    if os.path.exists(graph_file) and os.path.exists(node_mapping_file):
        print(f"Loading existing graph for {meeting_id}...")
        graph = nx.read_graphml(graph_file)
        node_mapping = pd.read_csv(node_mapping_file)
    else:
        print(f"Building causal graph for {meeting_id}...")
        graph, _ = build_causal_graph(df, meeting_id=meeting_id)
        save_graph(graph, graph_file)
        node_mapping = create_node_mapping(df, meeting_id)
        node_mapping.to_csv(node_mapping_file, index=False)
    
    # Step 4: Extract causes
    print("Extracting causes...")
    extraction_result = extract_causes(query, df, graph, node_mapping, meeting_id)
    
    # Step 5: Generate explanation
    print("Generating explanation...")
    result = generate_explanation(query, extraction_result, df, meeting_id)
    
    return result

if __name__ == "__main__":
    # Test the pipeline
    query = "What escalations happened during the meet?"
    result = process_meeting("meetings.jsonl", query, meeting_id="mtg_001")
    
    print("\n" + "="*50)
    print("RESULT:")
    print("="*50)
    print(json.dumps(result, indent=2))

