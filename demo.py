"""
Gradio demo for the causal explanation system.
"""
import gradio as gr
import json
import pandas as pd
import networkx as nx
from pipeline import process_meeting
import tempfile
import os

def explain(transcript_file, query):
    """
    Main function for Gradio interface.
    
    Args:
        transcript_file: Uploaded file object
        query: Query string
    
    Returns:
        JSON string with explanation
    """
    if transcript_file is None:
        return json.dumps({"error": "Please upload a transcript file"}, indent=2)
    
    if not query or query.strip() == "":
        return json.dumps({"error": "Please enter a query"}, indent=2)
    
    try:
        temp_path = None
        # Handle file upload
        if hasattr(transcript_file, 'name'):
            # Gradio file object
            temp_path = transcript_file.name
        elif isinstance(transcript_file, str):
            # File path string
            temp_path = transcript_file
        else:
            # Try to read as file-like object
            with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
                content = transcript_file.read() if hasattr(transcript_file, 'read') else str(transcript_file)
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
                f.write(content)
                temp_path = f.name
        
        # Process the meeting
        result = process_meeting(temp_path, query)
        
        return json.dumps(result, indent=2)
    
    except Exception as e:
        import traceback
        error_msg = f"Error processing: {str(e)}\n{traceback.format_exc()}"
        return json.dumps({"error": error_msg}, indent=2)

# Create Gradio interface
iface = gr.Interface(
    fn=explain,
    inputs=[
        gr.File(label="Upload Meeting Transcript (JSONL format)", file_types=[".jsonl", ".json"]),
        gr.Textbox(
            label="Query",
            placeholder="e.g., What escalations happened during the meet?",
            lines=2
        )
    ],
    outputs=gr.JSON(label="Explanation Result"),
    title="Query-Driven Evidence-Based Causal Explanation",
    description="""
    Upload a meeting transcript in JSONL format and enter a query about escalations, tensions, or conflicts.
    The system will analyze the conversation and provide a causal explanation with evidence.
    
    **Example JSONL format:**
    ```json
    {"id":"mtg_001","turns":[{"turn_id":0,"speaker":"Alice","text":"..."}]}
    ```
    """,
    examples=[
        ["meetings.jsonl", "What escalations happened during the meet?"],
        ["meetings.jsonl", "What caused the tension in the meeting?"],
        ["meetings.jsonl", "What led to the conflict?"]
    ] if os.path.exists("meetings.jsonl") else None
)

if __name__ == "__main__":
    iface.launch(share=False, server_name="0.0.0.0", server_port=7860)

