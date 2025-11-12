"""
Script to run the complete pipeline end-to-end.
"""
import os
import subprocess
import sys

def run_step(step_name, script_name, *args):
    """Run a pipeline step."""
    print(f"\n{'='*60}")
    print(f"Step: {step_name}")
    print(f"{'='*60}")
    try:
        cmd = [sys.executable, script_name] + list(args)
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Warnings/Errors:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}:")
        print(e.stdout)
        print(e.stderr)
        return False
    except FileNotFoundError:
        print(f"Script {script_name} not found. Skipping...")
        return False

def main():
    """Run all pipeline steps."""
    steps = [
        ("Create Dataset", "create_dataset.py"),
        ("Extract Features", "feature_extraction.py"),
        ("Build Causal Graphs", "causal_graph.py"),
    ]
    
    for step_name, script_name in steps:
        if not run_step(step_name, script_name):
            print(f"Failed at step: {step_name}")
            return
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run 'python demo.py' to launch the Gradio interface")
    print("2. Run 'python evaluate.py' to evaluate the system")
    print("3. Run 'python pipeline.py' to test a single query")

if __name__ == "__main__":
    main()

