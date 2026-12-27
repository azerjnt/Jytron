"""Small helpers shared by Jytron integration tests.

Some tests deliberately concatenate a library into a temporary driver instead of
using an ``include``.  Relative includes in that concatenated source would
otherwise be resolved beside the temporary driver.  Keep the original library
lookup semantics and make those test-only includes absolute.
"""

from pathlib import Path


def transformer_stream_source(root: str | Path) -> str:
    root = Path(root)
    src = (root / "lib" / "transformer_stream.jy").read_text(encoding="utf-8")
    for name in ("joe.jy", "jtq.jy"):
        src = src.replace(
            f'include "{name}"',
            f'include "{(root / "lib" / name).as_posix()}"',
        )
    return src
