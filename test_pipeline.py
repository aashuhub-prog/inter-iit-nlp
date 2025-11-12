"""
Quick test script to verify the pipeline works.
"""
import json
import os

def test_pipeline():
    """Test the complete pipeline."""
    print("Testing Query-Driven Causal Explanation Pipeline")
    print("=" * 60)
    
    # Step 1: Create dataset
    print("\n1. Creating dataset...")
    if not os.path.exists("meetings.jsonl"):
        from create_dataset import create_dataset
        create_dataset()
        print("✓ Dataset created")
    else:
        print("✓ Dataset already exists")
    
    # Step 2: Extract features
    print("\n2. Extracting features...")
    try:
        from feature_extraction import extract_features
        df = extract_features("meetings.jsonl")
        print(f"✓ Extracted features for {len(df)} turns")
        if not os.path.exists("features.csv"):
            df.to_csv("features.csv", index=False)
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Step 3: Build causal graph
    print("\n3. Building causal graph...")
    try:
        import pandas as pd
        import networkx as nx
        from causal_graph import build_causal_graph, create_node_mapping, save_graph
        
        df = pd.read_csv("features.csv")
        meeting_id = "mtg_001"
        graph, _ = build_causal_graph(df, meeting_id=meeting_id)
        save_graph(graph, f"{meeting_id}.graphml")
        mapping = create_node_mapping(df, meeting_id)
        mapping.to_csv(f"{meeting_id}_node_to_turn.csv", index=False)
        print(f"✓ Graph built with {len(graph.nodes())} nodes and {len(graph.edges())} edges")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Step 4: Test query extraction
    print("\n4. Testing query extraction...")
    try:
        from query_extractor import extract_causes
        query = "What escalations happened during the meet?"
        result = extract_causes(query, df, graph, mapping, meeting_id)
        print(f"✓ Found {len(result['target_turns'])} target turns")
        print(f"✓ Found {len(result['causes'])} causes")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Step 5: Test explanation generation
    print("\n5. Testing explanation generation...")
    try:
        from explanation_generator import generate_explanation
        result = generate_explanation(query, result, df, meeting_id)
        print("✓ Explanation generated:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Step 6: Test full pipeline
    print("\n6. Testing full pipeline...")
    try:
        from pipeline import process_meeting
        result = process_meeting("meetings.jsonl", query, meeting_id="mtg_001")
        print("✓ Full pipeline completed")
        print("\nFinal result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_pipeline()
    exit(0 if success else 1)

