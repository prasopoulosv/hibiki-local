import json
import re
import unicodedata
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
RUN = REPO / ".hibiki/research/mikis-next-stage"
PERSONA = REPO / "service/data/mikis_theodorakis"
AUDIT = REPO / "research/mikis-audit/mikis-diagnostic-audit.zip"
PREFIX = "mikis-diagnostic-audit/"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalized(text):
    folded = unicodedata.normalize("NFD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))))
