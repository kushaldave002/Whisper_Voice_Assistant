"""Check the installed browser asset without loading the speech models."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        subprocess.run([*pip, "wheel", "--no-deps", "--no-build-isolation",
                        "--no-index", str(ROOT)], cwd=dest, check=True)
        wheel, = dest.glob("*.whl")
        subprocess.run([*pip, "install", "--no-index", "--no-deps",
                        "--target", str(dest), str(wheel)], cwd=dest, check=True)
        subprocess.run([sys.executable, "-I", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from voice_ui import INDEX
assert INDEX.resolve().is_relative_to(Path.cwd().resolve())
assert b'Whisper Voice Assistant' in INDEX.read_bytes()
assert INDEX.read_bytes() == Path(sys.argv[1]).read_bytes()
""", str(ROOT / "voice_ui/index.html")], cwd=dest, check=True)


if __name__ == "__main__":
    main()
