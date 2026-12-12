import json, glob, os, random, shutil

base = "dentex_raw/training_data/quadrant-enumeration-disease"
data = json.load(open(f"{base}/train_quadrant_enumeration_disease.json"))
print("Classes:", data["categories_3"])

imgs = {os.path.basename(p): p for p in glob.glob(f"{base}/xrays/*")}
print("Images found:", len(imgs))

cats = sorted(data["categories_3"], key=lambda c: c["id"])
id_map = {c["id"]: i for i, c in enumerate(cats)}
names = [c["name"] for c in cats]

boxes = {}
for a in data["annotations"]:
    boxes.setdefault(a["image_id"], []).append(a)

root = os.path.abspath("yolo_data")
for s in ["train", "val"]:
    os.makedirs(f"{root}/images/{s}", exist_ok=True)
    os.makedirs(f"{root}/labels/{s}", exist_ok=True)

random.seed(42)
images = data["images"][:]
random.shuffle(images)
n_train = int(0.8 * len(images))

for i, im in enumerate(images):
    split = "train" if i < n_train else "val"
    W, H = im["width"], im["height"]
    shutil.copy(imgs[im["file_name"]], f"{root}/images/{split}/{im['file_name']}")
    lines = []
    for a in boxes.get(im["id"], []):
        x, y, w, h = a["bbox"]
        cls = id_map[a["category_id_3"]]
        lines.append(f"{cls} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
    name = os.path.splitext(im["file_name"])[0]
    open(f"{root}/labels/{split}/{name}.txt", "w").write("\n".join(lines))

root_fwd = root.replace("\\", "/")
with open("dentex.yaml", "w") as f:
    f.write(f"path: {root_fwd}\ntrain: images/train\nval: images/val\nnames:\n")
    for i, n in enumerate(names):
        f.write(f"  {i}: {n}\n")

print("Train:", n_train, "Val:", len(images) - n_train)
print(open("dentex.yaml").read())