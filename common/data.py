"""Read the course ZIPs or their extracted copies using the same member names."""
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile
import zlib

DATA = Path(__file__).resolve().parents[2] / "DM_2026_Dataset"


class Directory:
    def __init__(self, root):
        self.root = root.resolve()
        self.files = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
                      if p.is_file() and "__MACOSX" not in p.parts
                      and not p.name.startswith(".") and p.resolve().is_relative_to(self.root)}

    def namelist(self):
        return list(self.files)

    def open(self, name):
        return self.files[name].open("rb")

    def read(self, name):
        return self.files[name].read_bytes()


@contextmanager
def course_data(path):
    """Accept either DATA/X.zip, DATA/X/X/... or DATA/X/... ."""
    path = Path(path)
    if path.is_file():
        with ZipFile(path) as archive:
            yield archive
        return
    folder = path.with_suffix("")
    if not folder.is_dir():
        raise FileNotFoundError(f"Expected {path} or {folder}")
    if path.stem == "course-report-template":
        root = folder if (folder / "styles").is_dir() else folder / path.stem
        if not (root / "styles").is_dir():
            raise FileNotFoundError(root / "styles")
    elif (folder / path.stem).is_dir():
        root = folder
    else:
        # Restrict enumeration to this dataset even when only one level is present.
        directory = Directory(folder)
        directory.files = {f"{folder.name}/{k}": v for k, v in directory.files.items()}
        yield directory
        return
    yield Directory(root)


def crc(archive, name):
    if isinstance(archive, ZipFile):
        return archive.getinfo(name).CRC
    return zlib.crc32(archive.read(name))
