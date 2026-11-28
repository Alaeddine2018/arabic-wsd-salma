"""Convert SALMA v1.1 (SALMA_SingleWord_Annotations.json) to one JSON line per sentence,
and write the glosses of all concepts to a separate file.

    python scripts/prepare_salma.py SALMA_SingleWord_Annotations.json data/salma.jsonl data/glosses.json
"""
import json
import sys


def main(src, dst, gloss_path):
    data = json.load(open(src, encoding="utf-8"))
    counts = {}
    with open(dst, "w", encoding="utf-8") as out:
        for s in data:
            # sentence_id 417 is used by five different records in v1.1
            k = counts.get(s["sentence_id"], 0)
            counts[s["sentence_id"]] = k + 1
            sent_id = str(s["sentence_id"]) if k == 0 else f'{s["sentence_id"]}_{k}'

            tokens, annotations = [], []
            for i, t in enumerate(s["tokens"]):
                tokens.append(t["token"])
                scores = {}
                for c in t.get("concepts") or []:
                    cid = str(c["concept_id"])
                    scores[cid] = max(scores.get(cid, 0), c["score"])
                if scores:
                    annotations.append({
                        "index": i,
                        "lemma_id": t.get("lemma_id"),
                        "pos": t.get("pos"),
                        "candidates": [{"concept_id": c, "score": v} for c, v in scores.items()],
                    })
            out.write(json.dumps({"sent_id": sent_id, "tokens": tokens, "annotations": annotations},
                                 ensure_ascii=False) + "\n")

    glosses = {str(c["concept_id"]): c.get("gloss") or ""
               for s in data for t in s["tokens"] for c in (t.get("concepts") or [])}
    json.dump(glosses, open(gloss_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(data)} sentences, {len(glosses)} glosses")


if __name__ == "__main__":
    main(*sys.argv[1:4])
