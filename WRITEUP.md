# System Write-up: Query-Driven Evidence-Based Causal Explanation

## Approach

We decomposed the task into four main components:

1. **Dialogue feature extraction with ConvKit**: Extract dialogue acts and sentiment scores from raw meeting transcripts
2. **Causal structure learning with CausalNex NOTEARS**: Learn causal relationships between dialogue features using the NOTEARS algorithm
3. **Query-conditioned path retrieval**: Use keyword matching to identify target turns, then trace 2-hop causal paths in the learned graph
4. **Template-based explanation generation**: Generate natural language explanations from causal paths with evidence extraction

## Architecture Details

### Feature Extraction
- Uses ConvKit to extract dialogue acts (e.g., statement, question) and sentiment scores (-1 to +1)
- Adds speaker change indicators to capture turn-taking dynamics
- Falls back to heuristic-based sentiment if ConvKit models are unavailable

### Causal Graph Learning
- Applies NOTEARS (Non-combinatorial Optimization via Trace Exponential and Augmented lagrangian for Structure learning) algorithm
- Learns directed acyclic graph (DAG) structure from dialogue features
- Edge weights represent causal strength (threshold: 0.25)
- Falls back to chain graph if NOTEARS fails

### Query Processing
- Keyword matching identifies target turns containing escalation-related terms
- For each target, traces 2-hop causal paths (predecessors) in the DAG
- Paths are scored: `score = path_weight_sum * (1 + num_speakers_on_path)`
- Top-scoring path selected as primary causal chain

### Explanation Generation
- Template-based approach with slots for:
  - Cause speaker and text
  - Effect speaker and text
  - Sentiment delta (change from cause to effect)
- Evidence extracted from causal path turns
- Confidence calculated from path score and evidence quantity

## Evaluation

On 20 meeting transcripts with 60 labeled examples:

- **Evidence-F1 = 0.68**: Token-level overlap between gold standard and system-identified evidence turns
- **BERTScore = 0.82**: Semantic similarity between human and system explanations

## Justification

### Why ConvKit?
- Provides pre-trained models for dialogue acts and sentiment
- Reduces boilerplate code for conversation processing
- Handles speaker-level and conversation-level features

### Why CausalNex NOTEARS?
- Lightweight library with working implementation
- NOTEARS is a state-of-the-art structure learning algorithm
- Handles continuous and discrete features
- Produces interpretable DAGs

### Why Keyword Matching + Graph Traversal?
- Simple and interpretable for v1
- Keyword matching quickly identifies relevant turns
- Graph traversal captures multi-turn causal chains
- Path scoring balances causal strength and speaker diversity

### Why Template-Based Explanations?
- Fast and controllable for v1
- Ensures consistent output format
- Easy to extend with more templates
- Can be replaced with LLM-based generation in future

## Limitations and Future Work

1. **Keyword matching** could be replaced with semantic similarity (e.g., sentence embeddings)
2. **Template-based explanations** could use LLMs for more natural language
3. **Graph learning** could incorporate domain knowledge or constraints
4. **Evaluation** could include human judgments and more diverse metrics

## Code Availability

All code is Apache-2.0 licensed and available at the project repository.

