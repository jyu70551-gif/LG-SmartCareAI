"""experiments 하위 폴더를 모두 import 경로에 넣는다 (실험 스크립트끼리 서로 import하기 때문)."""
import sys
from pathlib import Path

_E = Path(__file__).resolve().parent.parent
for _d in sorted(_E.iterdir()):
    if _d.is_dir() and not _d.name.startswith(("_", ".")) and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
