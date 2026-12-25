"""Apply only to the previously distributed AeroNav course. Preserve runs."""

from pathlib import Path
from datetime import datetime
import hashlib, shutil, os

src = Path(__file__).resolve().parent
root = src.parent
course = root / "course.py"
if not course.is_file():
    raise SystemExit(
        "Extract inside AeroNav/NativeUpdate, next to the original course.py"
    )


def data(file):
    return file.read_bytes().replace(b"\r\n", b"\n")


if (
    data(course) != data(src / "course.py")
    and hashlib.sha256(data(course)).hexdigest()
    != "ae0761f094dab5412a4d438816efc27b1a966a3fc8b653af5e4f54b8ea9e4a21"
):
    raise SystemExit(
        "Your course.py differs from the original. Left it untouched. You can run the updated copy directly in NativeUpdate."
    )
backup = root / ("backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
backup.mkdir()
for name in ["aero_controls.py", "course.py"]:
    path = root / name
    if path.exists():
        shutil.copy2(path, backup / name)
    tmp = backup / (name + ".new")
    shutil.copy2(src / name, tmp)
    os.replace(tmp, path)
print("Original files backed up in", backup)
print("Ready. Training data preserved.")
