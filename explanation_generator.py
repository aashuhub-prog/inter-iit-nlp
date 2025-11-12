"""
Generate English explanations from causal paths using templates.
"""
import pandas as pd

def generate_explanation(query, extraction_result, df, meeting_id):
    """
    Generate English explanation from extraction results.
    
    Args:
        query: The original query
        extraction_result: Result from query_extractor.extract_causes
        df: Features dataframe
        meeting_id: Meeting ID
    
    Returns:
        dict with explanation, evidence, and confidence
    """
    df_meeting = df[df["meeting_id"] == meeting_id].copy()
    
    if not extraction_result["top_path"] or not extraction_result["causes"]:
        # Fallback explanation
        explanation = "No clear escalation pattern was identified in this meeting."
        evidence = []
        confidence = 0.3
    else:
        top_path = extraction_result["top_path"]
        causes = extraction_result["causes"]
        target_turn_id = top_path["target_turn_id"]
        
        # Get target turn info
        target_row = df_meeting[df_meeting["turn_id"] == target_turn_id]
        if target_row.empty:
            explanation = "Unable to generate explanation."
            evidence = []
            confidence = 0.3
        else:
            target_speaker = target_row.iloc[0]["speaker"]
            target_text = target_row.iloc[0]["text"]
            target_sentiment = target_row.iloc[0]["senti"]
            
            # Get cause info
            cause = causes[0]  # Primary cause
            cause_turn_id = cause["turn_id"]
            cause_row = df_meeting[df_meeting["turn_id"] == cause_turn_id]
            
            if not cause_row.empty:
                cause_sentiment = cause_row.iloc[0]["senti"]
                delta = target_sentiment - cause_sentiment
            else:
                delta = 0.0
            
            # Generate explanation using template
            if "escalation" in query.lower() or "escalated" in query.lower():
                explanation = (
                    f"The meeting escalated after {cause['speaker']} said \"{cause['text'][:50]}...\", "
                    f"which triggered a response from {target_speaker} saying \"{target_text[:50]}...\"."
                )
            elif "tension" in query.lower():
                explanation = (
                    f"Tension arose when {cause['speaker']} {cause['text'][:50]}..., "
                    f"leading to frustration from {target_speaker}."
                )
            elif "conflict" in query.lower():
                explanation = (
                    f"Conflict started when {cause['speaker']} {cause['text'][:50]}..., "
                    f"causing defensive responses from {target_speaker}."
                )
            else:
                explanation = (
                    f"The meeting escalated after {cause['speaker']} said \"{cause['text'][:50]}...\", "
                    f"which triggered a response from {target_speaker}."
                )
            
            # Build evidence list
            evidence = []
            
            # Add cause as evidence
            evidence.append({
                "turn_id": int(cause["turn_id"]),
                "speaker": cause["speaker"],
                "text": cause["text"],
                "role": "cause"
            })
            
            # Add target as evidence
            evidence.append({
                "turn_id": int(target_turn_id),
                "speaker": target_speaker,
                "text": target_text,
                "role": "effect"
            })
            
            # Add additional causes if available
            for c in causes[1:]:
                evidence.append({
                    "turn_id": int(c["turn_id"]),
                    "speaker": c["speaker"],
                    "text": c["text"],
                    "role": "cause"
                })
            
            # Calculate confidence based on path score and number of evidence turns
            base_confidence = min(0.9, 0.5 + (top_path["score"] / 10))
            confidence = min(0.95, base_confidence + (len(evidence) * 0.1))
    
    return {
        "query": query,
        "explanation": explanation,
        "evidence": evidence,
        "confidence": round(confidence, 2)
    }

if __name__ == "__main__":
    # Test
    from query_extractor import extract_causes
    import networkx as nx
    
    df = pd.read_csv("features.csv")
    graph = nx.read_graphml("mtg_001.graphml")
    node_mapping = pd.read_csv("mtg_001_node_to_turn.csv")
    
    query = "What escalations happened during the meet?"
    extraction_result = extract_causes(query, df, graph, node_mapping, "mtg_001")
    
    result = generate_explanation(query, extraction_result, df, "mtg_001")
    
    import json
    print(json.dumps(result, indent=2))

