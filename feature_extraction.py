"""
Extract features from meeting transcripts using ConvKit.
Converts raw text to a table of features (dialogue acts, sentiment, etc.)
"""
import convokit
import pandas as pd
import json

def extract_features(jsonl_path="meetings.jsonl"):
    """
    Load meetings from JSONL and extract features using ConvKit.
    Returns a pandas DataFrame with features per turn.
    """
    # Load meetings
    meetings = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            meetings.append(json.loads(line.strip()))
    
    # Convert to ConvKit format
    utterances = []
    for meeting in meetings:
        meeting_id = meeting["id"]
        for turn in meeting["turns"]:
            utterances.append({
                "id": f"{meeting_id}_turn_{turn['turn_id']}",
                "speaker": turn["speaker"],
                "text": turn["text"],
                "conversation_id": meeting_id,
                "reply_to": None,  # We'll infer this
                "timestamp": turn["turn_id"]
            })
    
    # Create corpus
    corpus = convokit.Corpus(utterances=utterances)
    
    # Add dialogue-act tags
    try:
        corpus = convokit.SpeakerConvoDAModel().transform(corpus)
    except Exception as e:
        # Fallback if model not available
        print(f"Warning: Dialogue act model not available ({e}), using default")
        for utt in corpus.iter_utterances():
            utt.meta["da"] = "statement"
    
    # Add sentiment (-1 ... +1)
    try:
        corpus = convokit.SentimentTransformer().transform(corpus)
    except Exception as e:
        # Fallback: simple sentiment using heuristic
        print(f"Warning: Sentiment transformer not available ({e}), using simple heuristic")
        negative_words = ["frustrated", "upset", "angry", "disagree", "wrong", "never", "reject", 
                         "dismiss", "inappropriate", "blocked", "accusation", "blame", "anxious"]
        positive_words = ["good", "great", "agree", "yes", "thanks", "excellent", "perfect"]
        
        for utt in corpus.iter_utterances():
            text_lower = utt.text.lower()
            if any(word in text_lower for word in negative_words):
                utt.meta["sentiment"] = -0.5
            elif any(word in text_lower for word in positive_words):
                utt.meta["sentiment"] = 0.5
            else:
                utt.meta["sentiment"] = 0.0
    
    # Flatten to pandas
    df = corpus.get_utterances_dataframe()
    
    # Extract relevant columns
    if "meta.da" in df.columns:
        df["da"] = df["meta.da"]
    else:
        df["da"] = "statement"
    
    if "meta.sentiment" in df.columns:
        df["senti"] = df["meta.sentiment"]
    else:
        df["senti"] = df.get("meta.sentiment", 0.0)
    
    # Add speaker_change feature
    df = df.sort_values(["conversation_id", "timestamp"])
    df["speaker_change"] = (df["speaker"] != df["speaker"].shift(1)).astype(int)
    df.loc[df.groupby("conversation_id").head(1).index, "speaker_change"] = 0
    
    # Extract meeting_id and turn_id from utterance id
    df["meeting_id"] = df["id"].str.split("_turn_").str[0]
    df["turn_id"] = df["id"].str.split("_turn_").str[1].astype(int)
    
    # Select relevant columns
    result_df = df[["id", "meeting_id", "turn_id", "speaker", "text", "da", "senti", "speaker_change"]].copy()
    
    return result_df

if __name__ == "__main__":
    df = extract_features()
    print(f"Extracted features for {len(df)} turns")
    print(df.head())
    df.to_csv("features.csv", index=False)
    print("Saved to features.csv")

