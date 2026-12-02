"""유사 고객 사례 검색 — 팀 DCX 분석(n8n, run dcx_20261124_1728_h8nb) 결과의 세탁기 글을 재사용.

팀원이 준 tagged.csv(가전 고장·A/S 7,009건)에서 세탁기 언급 글만 뽑아 data/dcx/ 에 두고,
ko-sroberta(768차원)로 임베딩해 검색한다. 사례마다 팀 분석의 Actor 이름과 증상 태그를 붙인다.

데이터 준비 (한 번):  python cases.py --build <tagged.csv 경로>
원문·링크가 있으니 팀 안에서만 쓴다 (외부 공유 시 data/dcx/ 를 뺀다).
"""
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(BASE, "data", "dcx")
DOCS = os.path.join(DIR, "washer_docs.csv")
EMB = os.path.join(DIR, "washer_emb_ko.npy")
RUN = "dcx_20261124_1728_h8nb"
MODEL = "jhgan/ko-sroberta-multitask"
SRC = {"youtube": "유튜브", "dcinside": "디시", "naver_cafe": "네이버 카페", "naver_kin": "지식iN",
       "daum_cafe": "다음 카페", "clien": "클리앙", "naver_blog": "네이버 블로그", "ppomppu": "뽐뿌"}


def _text(d):
    return (d.title.fillna("") + " " + d.content.fillna("")).str.strip()


def build(tagged_csv):
    from sentence_transformers import SentenceTransformer
    d = pd.read_csv(tagged_csv, dtype={"doc_id": str})
    d = d[d.appliance.astype(str).str.contains("세탁기")]
    d = d[["doc_id", "source", "date", "title", "url", "actor_id", "actor_name", "symptom_tags", "content"]].reset_index(drop=True)
    os.makedirs(DIR, exist_ok=True)
    d.to_csv(DOCS, index=False, encoding="utf-8-sig")
    model = SentenceTransformer(MODEL, device="cpu")
    emb = model.encode(_text(d).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB, emb.astype(np.float32))
    print(f"세탁기 글 {len(d)}건 → {DOCS}, {EMB}")


@lru_cache(maxsize=1)
def _index():
    from sentence_transformers import SentenceTransformer
    docs = pd.read_csv(DOCS, dtype={"doc_id": str})
    return docs, np.load(EMB), SentenceTransformer(MODEL, device="cpu")


def similar(query, k=3):
    docs, emb, model = _index()
    q = model.encode([query], normalize_embeddings=True)[0]
    sim = emb @ q
    out = []
    for i in np.argsort(-sim)[:k]:
        d = docs.iloc[i]
        out.append({"doc_id": f"{RUN}/{d.doc_id}", "platform": SRC.get(d.source, d.source),
                    "title": d.title if isinstance(d.title, str) else "",
                    "snippet": str(d.content).replace("\n", " ")[:140], "similarity": round(float(sim[i]), 3),
                    "persona": d.actor_name if isinstance(d.actor_name, str) else "-",
                    "symptoms": d.symptom_tags if isinstance(d.symptom_tags, str) else ""})
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        build(sys.argv[2])
    else:
        print(__doc__)
