"""data/*.txt -> data_jsonl/*.jsonl 변환 (조문/Q&A 1개 = 1청크)
기존 규정집 jsonl 형식: {"id", "page_content", "metadata"}"""
import json, re
from pathlib import Path

SRC, DST = Path("docs"), Path("data")
DST.mkdir(exist_ok=True)

HEAD = re.compile(r"^(제\d+조(?:의\d+)?|Q\d+)\((.+)\)$")
REF = re.compile(r"제\d+조(?:의\d+)?")

def parse(path: Path):
    meta, chunks, cur = {}, [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            k, _, v = line[1:].partition(":")
            meta[k.strip()] = v.strip()
            continue
        if not line.strip():
            continue
        m = HEAD.match(line.strip())
        if m:
            cur = {"no": m.group(1), "title": m.group(2), "body": []}
            chunks.append(cur)
        elif cur:
            cur["body"].append(line.strip())
    return meta, chunks

for f in sorted(SRC.glob("*.txt")):
    meta, chunks = parse(f)
    name = re.sub(r"\s*\(약칭.*\)", "", meta.get("법령명") or meta.get("문서명"))
    code = meta["규정번호"]
    out = DST / (f.stem + ".jsonl")
    with out.open("w", encoding="utf-8") as fp:
        for i, c in enumerate(chunks, 1):
            body = " ".join(c["body"])
            refs = sorted({r for r in REF.findall(body) if r != c["no"]})
            rec = {
                "id": f"{code}_{i:03d}",
                "page_content": f"[{name}] {c['no']}({c['title']}) {body}",
                "metadata": {
                    "분류기준": meta.get("분류기준", ""),
                    "규정명": name,
                    "규정번호": code,
                    "source_file": f.name,
                    "조번호": c["no"],
                    "조제목": c["title"],
                    "참조": refs,
                },
            }
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{out}: {len(chunks)} chunks")