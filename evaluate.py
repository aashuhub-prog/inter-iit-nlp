"""
Evaluation metrics: Evidence Overlap F1 and BERTScore.
"""
import pandas as pd
import json
from pipeline import process_meeting
from collections import Counter

def tokenize(text):
    """Simple tokenization."""
    return text.lower().split()

def evidence_overlap_f1(gold_turn_ids, system_turn_ids, df):
    """
    Calculate F1 score based on evidence turn overlap.
    
    Args:
        gold_turn_ids: List of turn IDs from gold standard
        system_turn_ids: List of turn IDs from system
        df: DataFrame with turn information
    
    Returns:
        float: F1 score
    """
    gold_set = set(gold_turn_ids)
    system_set = set(system_turn_ids)
    
    if len(gold_set) == 0 and len(system_set) == 0:
        return 1.0
    
    if len(gold_set) == 0 or len(system_set) == 0:
        return 0.0
    
    # Get texts for token-level comparison
    gold_texts = []
    for tid in gold_turn_ids:
        turn_row = df[df["turn_id"] == tid]
        if not turn_row.empty:
            gold_texts.append(turn_row.iloc[0]["text"])
    
    system_texts = []
    for tid in system_turn_ids:
        turn_row = df[df["turn_id"] == tid]
        if not turn_row.empty:
            system_texts.append(turn_row.iloc[0]["text"])
    
    # Token-level overlap
    gold_tokens = set()
    for text in gold_texts:
        gold_tokens.update(tokenize(text))
    
    system_tokens = set()
    for text in system_texts:
        system_tokens.update(tokenize(text))
    
    if len(gold_tokens) == 0 and len(system_tokens) == 0:
        return 1.0
    
    if len(gold_tokens) == 0 or len(system_tokens) == 0:
        return 0.0
    
    intersection = gold_tokens & system_tokens
    precision = len(intersection) / len(system_tokens) if len(system_tokens) > 0 else 0
    recall = len(intersection) / len(gold_tokens) if len(gold_tokens) > 0 else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def bertscore_similarity(gold_explanation, system_explanation):
    """
    Calculate BERTScore between explanations.
    Falls back to simple word overlap if BERTScore not available.
    """
    try:
        from bert_score import score
        P, R, F1 = score([system_explanation], [gold_explanation], lang='en', verbose=False)
        return F1.item()
    except ImportError:
        # Fallback: simple word overlap
        gold_tokens = set(tokenize(gold_explanation))
        system_tokens = set(tokenize(system_explanation))
        
        if len(gold_tokens) == 0 and len(system_tokens) == 0:
            return 1.0
        
        if len(gold_tokens) == 0 or len(system_tokens) == 0:
            return 0.0
        
        intersection = gold_tokens & system_tokens
        union = gold_tokens | system_tokens
        
        return len(intersection) / len(union) if len(union) > 0 else 0.0

def evaluate(transcript_file="meetings.jsonl", gold_labels_file="gold_labels.csv"):
    """
    Evaluate the system on gold standard labels.
    
    Returns:
        dict with average F1 and BERTScore
    """
    # Load gold labels
    gold_df = pd.read_csv(gold_labels_file)
    
    # Load features
    from feature_extraction import extract_features
    df = extract_features(transcript_file)
    
    results = []
    
    for _, row in gold_df.iterrows():
        query = row["query"]
        gold_explanation = row["explanation"]
        gold_turn_ids = [int(x) for x in str(row["turn_ids"]).split(",")]
        meeting_id = row["meeting_id"]
        
        # Get system prediction
        try:
            result = process_meeting(transcript_file, query, meeting_id=meeting_id)
            
            system_turn_ids = [e["turn_id"] for e in result.get("evidence", [])]
            system_explanation = result.get("explanation", "")
            
            # Calculate metrics
            df_meeting = df[df["meeting_id"] == meeting_id]
            f1 = evidence_overlap_f1(gold_turn_ids, system_turn_ids, df_meeting)
            bertscore = bertscore_similarity(gold_explanation, system_explanation)
            
            results.append({
                "query": query,
                "meeting_id": meeting_id,
                "evidence_f1": f1,
                "bertscore": bertscore
            })
        except Exception as e:
            print(f"Error processing {meeting_id} with query '{query}': {e}")
            results.append({
                "query": query,
                "meeting_id": meeting_id,
                "evidence_f1": 0.0,
                "bertscore": 0.0
            })
    
    # Calculate averages
    results_df = pd.DataFrame(results)
    avg_f1 = results_df["evidence_f1"].mean()
    avg_bertscore = results_df["bertscore"].mean()
    
    return {
        "evidence_f1": round(avg_f1, 2),
        "bertscore": round(avg_bertscore, 2),
        "num_examples": len(results),
        "detailed_results": results
    }

if __name__ == "__main__":
    print("Evaluating system...")
    results = evaluate()
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Evidence-F1 = {results['evidence_f1']}")
    print(f"BERTScore = {results['bertscore']}")
    print(f"Number of examples: {results['num_examples']}")
    
    # Save detailed results
    pd.DataFrame(results["detailed_results"]).to_csv("evaluation_results.csv", index=False)
    print("\nDetailed results saved to evaluation_results.csv")

