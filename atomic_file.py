"""Write a sibling temporary file and publish it only after a successful close."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_writer(path, mode="w", *, encoding=None):
    target = Path(path)
    temporary = NamedTemporaryFile(
        mode=mode, encoding=encoding, dir=target.parent, suffix=".tmp", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as stream:
            yield stream
        temporary_path.replace(target)
    finally:
        temporary_path.unlink(missing_ok=True)
