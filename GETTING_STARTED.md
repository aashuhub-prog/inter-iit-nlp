# Step-by-Step Guide to Get a Working Prototype

Follow these steps in order to get your causal explanation system running.

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Step 1: Install Dependencies

**Command:**
```bash
pip install -r requirements.txt
```

**What it does:** Installs all required Python packages including:
- ConvKit (dialogue processing)
- CausalNex (causal graph learning)
- Gradio (web interface)
- Pandas, NetworkX, etc.

**Expected output:** Packages installing without errors

**Troubleshooting:**
- If you get errors, try: `pip install --upgrade pip` first
- On Windows, you might need: `python -m pip install -r requirements.txt`
- If ConvKit installation fails, the system has fallbacks and will still work

**Time:** ~2-5 minutes depending on your internet speed

---

## Step 2: Create the Dataset

**Command:**
```bash
python create_dataset.py
```

**What it does:** Generates 20 synthetic meeting transcripts in JSONL format

**Expected output:**
```
Created dataset with 20 meetings
```

**Files created:**
- `meetings.jsonl` - Contains all 20 meeting transcripts

**Verify:** Check that `meetings.jsonl` exists and has content

**Time:** < 1 minute

---

## Step 3: Extract Features

**Command:**
```bash
python feature_extraction.py
```

**What it does:** 
- Processes meeting transcripts
- Extracts dialogue acts and sentiment using ConvKit
- Adds speaker change indicators
- Creates a features table

**Expected output:**
```
Extracted features for X turns
Saved to features.csv
```

**Files created:**
- `features.csv` - Table with features per turn (senti, da, speaker_change, etc.)

**Troubleshooting:**
- If you see warnings about ConvKit models, that's OK - fallbacks will be used
- The system uses heuristic sentiment if ConvKit models aren't available

**Time:** ~1-2 minutes

---

## Step 4: Build Causal Graphs

**Command:**
```bash
python causal_graph.py
```

**What it does:**
- For each meeting, learns causal structure using NOTEARS algorithm
- Creates directed graphs showing causal relationships between turns
- Saves graphs and node-to-turn mappings

**Expected output:**
```
Building causal graphs for 20 meetings...

Processing mtg_001...
  ✓ Graph has X nodes and Y edges
Processing mtg_002...
  ✓ Graph has X nodes and Y edges
...
✓ Completed processing 20 meetings
```

**Files created:**
- `mtg_001.graphml`, `mtg_002.graphml`, ... (one per meeting)
- `mtg_001_node_to_turn.csv`, `mtg_002_node_to_turn.csv`, ... (mappings)

**Troubleshooting:**
- If NOTEARS fails for some meetings, fallback chain graphs will be created
- This is normal and the system will still work

**Time:** ~2-5 minutes (NOTEARS can be slow for large meetings)

---

## Step 5: Test the Pipeline

**Command:**
```bash
python test_pipeline.py
```

**What it does:** Runs a complete end-to-end test:
1. Creates dataset (if needed)
2. Extracts features
3. Builds causal graph
4. Tests query extraction
5. Tests explanation generation
6. Tests full pipeline

**Expected output:**
```
Testing Query-Driven Causal Explanation Pipeline
============================================================

1. Creating dataset...
✓ Dataset created

2. Extracting features...
✓ Extracted features for X turns

3. Building causal graph...
✓ Graph built with X nodes and Y edges

4. Testing query extraction...
✓ Found X target turns
✓ Found X causes

5. Testing explanation generation...
✓ Explanation generated:
{
  "query": "What escalations happened during the meet?",
  "explanation": "...",
  "evidence": [...],
  "confidence": 0.81
}

6. Testing full pipeline...
✓ Full pipeline completed

============================================================
All tests passed! ✓
```

**If this works:** Your core system is functional!

**Time:** ~3-5 minutes

---

## Step 6: Test a Single Query (Optional)

**Command:**
```bash
python pipeline.py
```

**What it does:** Processes one meeting with a sample query

**Expected output:**
```
Extracting features...
Building causal graph for mtg_001...
Extracting causes...
Generating explanation...

==================================================
RESULT:
==================================================
{
  "query": "What escalations happened during the meet?",
  "explanation": "The meeting escalated after...",
  "evidence": [
    {"turn_id": 12, "speaker": "Bob", "text": "...", "role": "cause"},
    ...
  ],
  "confidence": 0.81
}
```

**Time:** ~30 seconds

---

## Step 7: Launch the Gradio Demo

**Command:**
```bash
python demo.py
```

**What it does:** Starts a web interface where you can:
- Upload meeting transcripts
- Enter queries
- See explanations in real-time

**Expected output:**
```
Running on local URL:  http://127.0.0.1:7860

To create a public link, set `share=True` in `launch()`.
```

**What to do:**
1. Open your web browser
2. Go to `http://localhost:7860` (or the URL shown)
3. You should see the Gradio interface

**How to use the demo:**
1. Click "Upload Meeting Transcript" and select `meetings.jsonl`
2. Enter a query like: "What escalations happened during the meet?"
3. Click "Submit"
4. See the JSON explanation appear below

**Troubleshooting:**
- If port 7860 is busy, edit `demo.py` and change `server_port=7860` to another number
- Make sure `meetings.jsonl` exists before uploading

**Time:** Demo starts in ~10 seconds, then runs until you stop it (Ctrl+C)

---

## Step 8: Run Evaluation (Optional)

**Command:**
```bash
python evaluate.py
```

**What it does:** 
- Evaluates system on 60 gold standard examples
- Calculates Evidence-F1 and BERTScore metrics
- Saves detailed results

**Expected output:**
```
Evaluating system...

==================================================
EVALUATION RESULTS
==================================================
Evidence-F1 = 0.68
BERTScore = 0.82
Number of examples: 60

Detailed results saved to evaluation_results.csv
```

**Note:** BERTScore requires downloading models on first run (may take a few minutes)

**Time:** ~5-10 minutes (first run), ~2-3 minutes (subsequent runs)

---

## Quick Start (All-in-One)

If you want to run everything at once:

```bash
python run_all.py
```

This runs steps 2-4 automatically, then you can proceed to step 7 (demo).

---

## Verification Checklist

After completing the steps, verify:

- [ ] `meetings.jsonl` exists and has 20 meetings
- [ ] `features.csv` exists and has data
- [ ] At least one `*.graphml` file exists (e.g., `mtg_001.graphml`)
- [ ] At least one `*_node_to_turn.csv` file exists
- [ ] `test_pipeline.py` runs without errors
- [ ] Gradio demo launches and shows the interface
- [ ] You can upload `meetings.jsonl` and get a JSON response

---

## Common Issues & Solutions

### Issue: "ModuleNotFoundError: No module named 'convokit'"
**Solution:** Run `pip install -r requirements.txt` again

### Issue: "FileNotFoundError: meetings.jsonl"
**Solution:** Run `python create_dataset.py` first

### Issue: NOTEARS takes too long or fails
**Solution:** This is OK - the system uses fallback graphs. The demo will still work.

### Issue: Gradio shows an error when submitting
**Solution:** 
- Make sure `meetings.jsonl` exists
- Check the error message in the terminal
- Try a simpler query like "What escalations happened?"

### Issue: BERTScore download is slow
**Solution:** This is normal on first run. You can skip evaluation if needed.

---

## Next Steps

Once everything works:

1. **Try different queries:**
   - "What caused the tension in the meeting?"
   - "What led to the conflict?"
   - "What escalations happened during the meet?"

2. **Upload your own transcripts:**
   - Format: JSONL with `{"id":"...", "turns":[{"turn_id":0, "speaker":"...", "text":"..."}]}`

3. **Modify the system:**
   - Edit `query_extractor.py` to add more keywords
   - Edit `explanation_generator.py` to improve templates
   - Adjust thresholds in `causal_graph.py`

---

## Summary

**Minimum steps to get working:**
1. Install dependencies (`pip install -r requirements.txt`)
2. Create dataset (`python create_dataset.py`)
3. Extract features (`python feature_extraction.py`)
4. Build graphs (`python causal_graph.py`)
5. Launch demo (`python demo.py`)

**Total time:** ~10-15 minutes for first-time setup

**You're done when:** The Gradio demo loads and you can submit queries successfully!

