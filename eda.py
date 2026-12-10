import json
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")

def load_json_safe(path):
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]

# 1. dummy_baseline.ipynb 코드 확인 (Kaggle 제출 포맷 체크)
nb_path = DATA_DIR / "dummy_baseline.ipynb"
if nb_path.exists():
    print("===== dummy_baseline.ipynb =====")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            if src.strip():
                print(f"--- Code Cell {i} ---\n{src}\n")

# 2. JSON 파일 구조 확인
def inspect_data(filename):
    obj = load_json_safe(DATA_DIR / filename)
    print(f"\n===== {filename} =====")
    print("Type:", type(obj).__name__, "| Len:", len(obj))
    if isinstance(obj, list):
        sample = obj[0]
        print("Sample keys:", list(sample.keys()) if isinstance(sample, dict) else type(sample))
        for k, v in (sample.items() if isinstance(sample, dict) else []):
            print(f"  {k} ({type(v).__name__}): {str(v)[:180]}")
        items = obj
    elif isinstance(obj, dict):
        k0 = next(iter(obj))
        sample = obj[k0]
        print(f"First key: {k0} | Value type: {type(sample).__name__}")
        if isinstance(sample, dict):
            for k, v in sample.items():
                print(f"  {k} ({type(v).__name__}): {str(v)[:180]}")
        else:
            print("  Value:", str(sample)[:200])
        items = list(obj.values())
    return obj, items

catalog, cat_items = inspect_data("catalog.json")
train, train_items = inspect_data("train_gold.json")
test, test_items = inspect_data("test_queries.json")

# 3. Catalog 결측/타입 통계
print("\n[Catalog 필드 결측 통계]")
for field in ["title", "store", "features", "description"]:
    empty_cnt = sum(1 for x in cat_items if not x.get(field))
    types = Counter(type(x.get(field)).__name__ for x in cat_items)
    print(f"  {field}: empty {empty_cnt}/{len(cat_items)} ({empty_cnt/len(cat_items):.1%}) | types={dict(types)}")

# 4. Train item_id 중복 & category 통계
train_pids = [x["item_id"] for x in train_items if isinstance(x, dict) and "item_id" in x]
if train_pids:
    c = Counter(train_pids)
    print(f"\n[Train item_id] 총 {len(train_pids)}개 | 고유 {len(c)}개 | 최대 중복 {c.most_common(1)[0][1]}회")
    cat_id_set = set(catalog.keys()) if isinstance(catalog, dict) else {x["item_id"] for x in cat_items if "item_id" in x}
    in_cat = sum(1 for pid in train_pids if pid in cat_id_set)
    print(f"  catalog.json 포함 여부: {in_cat}/{len(train_pids)}")

train_cats = [x.get("category_path") for x in train_items if isinstance(x, dict) and x.get("category_path")]
if train_cats:
    print(f"[Train category_path] 존재 {len(train_cats)}개 | 고유 {len(set(train_cats))}개")

# 5. Reviews 길이 통계 (train / test)
for name, items in [("Train", train_items), ("Test", test_items)]:
    rev_key = None
    for cand in ["reviews", "review", "texts"]:
        if items and isinstance(items[0], dict) and cand in items[0]:
            rev_key = cand
            break
    if rev_key:
        lens = []
        counts = Counter()
        for x in items:
            revs = x.get(rev_key, [])
            counts[len(revs)] += 1
            if isinstance(revs, list):
                joined = " ".join(r if isinstance(r, str) else str(r) for r in revs)
                lens.append(len(joined.split()))
        lens.sort()
        n = len(lens)
        print(f"\n[{name} '{rev_key}' 통계] 개수 분포={dict(counts)}")
        print(f"  5개 합산 단어 수: min={lens[0]}, median={lens[n//2]}, p90={lens[int(n*0.9)]}, p99={lens[int(n*0.99)]}, max={lens[-1]}")

# 6. Taxonomy
tax_lines = (DATA_DIR / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
print(f"\n[Taxonomy] 총 {len(tax_lines)}줄 | 예시 3개:")
for line in tax_lines[:3]:
    print(" ", line)
