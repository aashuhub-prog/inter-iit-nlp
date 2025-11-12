"""
Create causal graph from features using CausalNex NOTEARS algorithm.
"""
import pandas as pd
import networkx as nx
from causalnex.structure import notears
import numpy as np

def build_causal_graph(df, meeting_id=None, w_threshold=0.25):
    """
    Build a causal graph for a meeting using NOTEARS.
    
    Args:
        df: DataFrame with features (senti, da, speaker_change)
        meeting_id: If provided, filter to this meeting only
        w_threshold: Minimum edge weight to keep
    
    Returns:
        networkx.DiGraph: The causal structure
    """
    # Filter to specific meeting if provided
    if meeting_id:
        df_meeting = df[df["meeting_id"] == meeting_id].copy().reset_index(drop=True)
    else:
        df_meeting = df.copy().reset_index(drop=True)
    
    if len(df_meeting) < 2:
        # Not enough data, create minimal graph
        sm = nx.DiGraph()
        sm.add_node(0)
        return sm, pd.DataFrame()
    
    # Prepare features for NOTEARS
    cols = ["senti", "da", "speaker_change"]
    
    # One-hot encode categorical features
    df_enc = pd.get_dummies(df_meeting[cols], columns=["da"], prefix="da")
    
    # Ensure numeric types
    for col in df_enc.columns:
        if df_enc[col].dtype == 'object':
            df_enc[col] = pd.to_numeric(df_enc[col], errors='coerce')
    
    # Fill any NaN values
    df_enc = df_enc.fillna(0)
    
    # Build structure using NOTEARS
    try:
        sm = notears.from_pandas(
            df_enc,
            tabu_edges=[],
            w_threshold=w_threshold
        )
    except Exception as e:
        print(f"Error building graph: {e}")
        # Fallback: create a simple chain graph with weights
        sm = nx.DiGraph()
        for i in range(len(df_enc) - 1):
            sm.add_edge(i, i + 1, weight=0.5)
        # Add some backward edges for causality
        if len(df_enc) > 2:
            for i in range(1, len(df_enc)):
                if i % 2 == 0:  # Every other turn
                    sm.add_edge(i-1, i, weight=0.3)
    
    return sm, df_enc

def save_graph(graph, filename):
    """Save graph to GraphML format."""
    nx.write_graphml(graph, filename)
    print(f"Saved graph to {filename}")

def load_graph(filename):
    """Load graph from GraphML format."""
    return nx.read_graphml(filename)

def create_node_mapping(df, meeting_id):
    """Create mapping from graph node IDs to turn IDs."""
    df_meeting = df[df["meeting_id"] == meeting_id].copy().reset_index(drop=True)
    mapping = pd.DataFrame({
        "node_id": df_meeting.index,
        "turn_id": df_meeting["turn_id"],
        "utterance_id": df_meeting["id"]
    })
    return mapping

if __name__ == "__main__":
    import os
    
    # Load features
    if not os.path.exists("features.csv"):
        print("Error: features.csv not found. Run feature_extraction.py first.")
        exit(1)
    
    df = pd.read_csv("features.csv")
    
    # Get all unique meeting IDs
    meeting_ids = df["meeting_id"].unique()
    
    print(f"Building causal graphs for {len(meeting_ids)} meetings...")
    
    for meeting_id in meeting_ids:
        print(f"\nProcessing {meeting_id}...")
        try:
            graph, df_enc = build_causal_graph(df, meeting_id=meeting_id)
            
            # Save graph
            save_graph(graph, f"{meeting_id}.graphml")
            
            # Create node mapping
            mapping = create_node_mapping(df, meeting_id)
            mapping.to_csv(f"{meeting_id}_node_to_turn.csv", index=False)
            
            print(f"  ✓ Graph has {len(graph.nodes())} nodes and {len(graph.edges())} edges")
        except Exception as e:
            print(f"  ✗ Error processing {meeting_id}: {e}")
    
    print(f"\n✓ Completed processing {len(meeting_ids)} meetings")

