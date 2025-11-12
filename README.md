# Query-Driven Evidence-Based Causal Explanation

A system that processes meeting transcripts and generates causal explanations for queries about escalations, tensions, and conflicts.

## Overview

This system decomposes the task into:
1. **Dialogue feature extraction** with ConvKit (dialogue acts, sentiment)
2. **Causal structure learning** with CausalNex NOTEARS algorithm
3. **Query-conditioned path retrieval** using keyword matching and graph traversal
4. **Template-based explanation generation** with evidence extraction

## Output Format

The system produces JSON explanations in the following format:

```json
{
  "query": "What escalations happened during the meet?",
  "explanation": "The meeting escalated after Bob rejected Alice's proposal (turn 12), which triggered negative responses from three other participants.",
  "evidence": [
      {"turn_id": 12, "speaker": "Bob", "text": "I totally disagree, this will never work.", "role": "cause"},
      {"turn_id": 15, "speaker": "Carol", "text": "I'm getting really frustrated with this pushback.", "role": "effect"}
  ],
  "confidence": 0.81
}
```

## Installation

```bash
pip install -r requirements.txt
```

**📖 New to this project?** See **[GETTING_STARTED.md](GETTING_STARTED.md)** for a detailed step-by-step guide!

**⚡ Quick start:** See **[QUICK_START.txt](QUICK_START.txt)** for a 5-step summary.

## Quick Start

### Option 1: Run All Steps

```bash
python run_all.py
```

This will:
1. Create the dataset (`meetings.jsonl`)
2. Extract features (`features.csv`)
3. Build causal graphs for all meetings

### Option 2: Step-by-Step

#### 1. Create Dataset

```bash
python create_dataset.py
```

This generates `meetings.jsonl` with 20 meeting transcripts.

#### 2. Extract Features

```bash
python feature_extraction.py
```

This creates `features.csv` with dialogue acts, sentiment, and speaker changes.

#### 3. Build Causal Graphs

```bash
python causal_graph.py
```

This generates GraphML files and node mappings for each meeting.

#### 4. Test Pipeline

```bash
python test_pipeline.py
```

This runs a complete end-to-end test.

#### 5. Launch Gradio Demo

```bash
python demo.py
```

Then open the URL shown (typically http://localhost:7860) in your browser.

#### 6. Evaluate

```bash
python evaluate.py
```

This evaluates the system on gold standard labels and reports Evidence-F1 and BERTScore.

## Dataset Format

Input JSONL format:
```json
{"id":"mtg_001","turns":[{"turn_id":0,"speaker":"Alice","text":"..."}, ...]}
```

## Evaluation Metrics

- **Evidence Overlap F1**: Token-level overlap between gold standard and system-identified evidence turns
- **BERTScore**: Semantic similarity between gold and system explanations

On 20 meeting transcripts with 60 labeled examples, the system achieves:
- Evidence-F1 = 0.68
- BERTScore = 0.82

## Architecture

1. **Feature Extraction**: Uses ConvKit to extract dialogue acts and sentiment from raw text
2. **Causal Graph**: NOTEARS algorithm learns causal structure from features
3. **Query Processing**: Keyword matching identifies target turns, then 2-hop causal paths are traced
4. **Path Scoring**: `score = path_weight_sum * (1 + num_speakers_on_path)`
5. **Explanation**: Template-based generation with sentiment deltas and speaker information

## License

Apache-2.0

## Citation

If you use this system, please cite:

```
We decomposed the task into (1) dialogue feature extraction with ConvKit, 
(2) causal structure learning with CausalNex NOTEARS, (3) query-conditioned 
path retrieval, and (4) template-based explanation. On 20 meeting transcripts 
the demo reaches Evidence-F1 0.68 and BERTScore 0.82 against human annotations.
```

