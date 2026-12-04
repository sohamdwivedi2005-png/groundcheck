"""Copy the installed Streamlit frontend into the Vercel function bundle."""

from pathlib import Path
from shutil import copytree

from streamlit.file_util import get_static_dir


if __name__ == "__main__":
    source = Path(get_static_dir())
    if not (source / "index.html").is_file():
        raise SystemExit("Streamlit's installed frontend files are missing.")
    destination = Path(__file__).resolve().parents[1] / "streamlit_frontend"
    copytree(source, destination, dirs_exist_ok=True)
    print("Copied the pinned Streamlit frontend for Vercel.")
