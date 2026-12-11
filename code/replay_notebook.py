"""Execute each notebook cell with IPython and save its actual output in a new copy."""
import argparse
from contextlib import chdir
import os
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat

ROOT = Path(__file__).resolve().parent


def execute(notebook, directory):
    shell = InteractiveShell.instance()
    number = 0
    with chdir(directory):
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            number += 1
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            if not result.success:
                result.raise_error()
            outputs = []
            for stream in ("stdout", "stderr"):
                value = getattr(captured, stream)
                if value:
                    outputs.append(nbformat.v4.new_output("stream", name=stream, text=value))
            for rich in captured.outputs:
                outputs.append(nbformat.v4.new_output("display_data", data=rich.data, metadata=rich.metadata))
            cell.outputs = outputs
            cell.execution_count = number
    nbformat.validate(notebook)
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New .ipynb file")
    parser.add_argument("--results", type=Path, help="A separate complete run from reproduce_study.py")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new notebook output filename")
    if args.results:
        os.environ["BRATS_ANALYSIS_RESULTS"] = str(args.results.resolve())
    notebook = nbformat.read(ROOT / "BraTS_Reviewer_Analysis.ipynb", as_version=4)
    number = execute(notebook, ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.out)
    print(f"Executed {number} code cells")


if __name__ == "__main__":
    main()
