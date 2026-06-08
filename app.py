import os
import json
import numpy as np
import cv2
import face_recognition
import torch
import clip
import re
import time

from flask import Flask, render_template, request, redirect, url_for, jsonify
from sentence_transformers import SentenceTransformer
from ultralytics import YOLO
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from sklearn.cluster import KMeans

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
TAG_FILE = "tags.json"
KNOWN_FACES_FILE = "models/known_faces.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("models", exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- SAFE JSON ----------------
def safe_load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            content = f.read().strip()
            if not content:
                return {}
            return json.loads(content)
    except:
        return {}

# ---------------- MODELS ----------------
print("Loading models...")

yolo_model = YOLO("yolov8n.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- CLIP ----------------
print("Loading CLIP...")
try:
    clip_model, preprocess = clip.load("RN50", device=device)
    print("✅ CLIP loaded")
except:
    clip_model = None
    preprocess = None
    print("❌ CLIP failed")

# ---------------- BLIP ----------------
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

print("✅ ALL MODELS LOADED")

# ---------------- LABELS ----------------
CANDIDATE_LABELS = [
    "wedding","birthday","party","celebration",
    "family","friends","group photo",
    "travel","beach","mountain",
    "festival","ceremony","saree",
    "food","cake","balloons","birthday cap",
    "bouquet","sunset","sunrise","decoration",
    "trophy","award","stage",
    "parrot","pigeon","peacock","sparrow","crow","eagle",
    "sunflower","rose","lily","lotus","tulip",
    "palm tree","coconut tree","pine tree","banyan tree",
    "book","notebook","textbook",
    "beach","mountain","temple","park","street"
]

# ---------------- HELPERS ----------------
def extract_meaningful_words(text):
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    stopwords = {
        "this","that","there","here","with","have","from","they","them",
        "their","about","into","over","after","before","between",
        "man","woman","person","people","image","photo","picture",
        "sitting","standing","looking","table","room","children"
    }
    return [w for w in words if w not in stopwords]

def load_known_faces():
    return safe_load_json(KNOWN_FACES_FILE)

def save_known_faces(data):
    with open(KNOWN_FACES_FILE, "w") as f:
        json.dump(data, f, indent=4)

# ---------------- COLOR DETECTION (FIXED & IMPROVED) ----------------
def get_dominant_colors(image_array, k=3):
    if image_array is None or image_array.size == 0:
        return []

    hsv = cv2.cvtColor(image_array, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)

    if len(pixels) > 3000:
        idx = np.random.choice(len(pixels), 3000, replace=False)
        pixels = pixels[idx]

    kmeans = KMeans(n_clusters=min(k, len(pixels)), n_init=10)
    kmeans.fit(pixels)

    colors = []

    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    total = sum(counts)

    for i, center in enumerate(kmeans.cluster_centers_):
        ratio = counts[i] / total

        # ✅ keep smaller but meaningful clusters
        if ratio < 0.05:
            continue

        h, s, v = center

        # ✅ remove dark noise
        if v < 50:
            continue

        # -------- WHITE / GRAY / BLACK (RELAXED) --------
        if s < 60:
            if v > 180:
                colors.append("white")
            elif v < 80:
                colors.append("black")
            else:
                colors.append("gray")
            continue

        # -------- COLOR DETECTION --------
        if h < 10 or h > 160:
            colors.append("red")
        elif h < 25:
            colors.append("orange")
        elif h < 35:
            colors.append("yellow")
        elif h < 85:
            colors.append("green")
        elif h < 130:
            colors.append("blue")
        else:
            colors.append("purple")

    return list(set(colors))

# ---------------- TAGGING ----------------
def get_tags(image_path):

    raw_image = Image.open(image_path).convert("RGB").resize((384, 384))
    inputs = blip_processor(raw_image, return_tensors="pt").to(device)

    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=30)

    caption = blip_processor.decode(out[0], skip_special_tokens=True).lower()
    important = extract_meaningful_words(caption)

    flower_types = ["sunflower","rose","lily","lotus","tulip"]

    for f in flower_types:
        if f in caption:
            important += [f, "flower", "flowers"]

    cv_img = cv2.imread(image_path)
    results = yolo_model(image_path)
    
    detected = []
    composite_tags = []

    for r in results:
        for box in r.boxes:
            if float(box.conf[0]) > 0.6:
                label = yolo_model.names[int(box.cls[0])].lower()
                
                if label not in ["person"]:
                    detected.append(label)
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if cv_img is not None:
                        crop = cv_img[y1:y2, x1:x2]
                        if crop.size > 0:
                            obj_colors = get_dominant_colors(crop, k=2)
                            for color in obj_colors:
                                composite_tags.append(f"{color} {label}")

    clip_tags = []
    if clip_model is not None:
        image_tensor = preprocess(raw_image).unsqueeze(0).to(device)
        text = clip.tokenize(CANDIDATE_LABELS).to(device)

        with torch.no_grad():
            img_f = clip_model.encode_image(image_tensor)
            txt_f = clip_model.encode_text(text)

            img_f /= img_f.norm(dim=-1, keepdim=True)
            txt_f /= txt_f.norm(dim=-1, keepdim=True)

            sim = (img_f @ txt_f.T).squeeze(0)
            values, indices = sim.topk(5)

            for val, idx in zip(values, indices):
                # ✅ stricter threshold
                if val.item() > 0.45:
                    clip_tags.append(CANDIDATE_LABELS[idx])

    context_tags = []
    if "cake" in caption:
        context_tags += ["birthday","cake","celebration"]

    color_tags = get_dominant_colors(cv_img, k=3) if cv_img is not None else []

    tags = context_tags + important + clip_tags + detected + composite_tags + color_tags

    bad = {
        "image","photo","picture","person","people",
        "thing","object","background","front","standing"
    }

    # ✅ cleaner filtering
    tags = list(dict.fromkeys([
        t.strip().lower()
        for t in tags
        if t not in bad and len(t) > 2
    ]))

    return tags[:25], caption

# ---------------- ROUTES (UNCHANGED) ----------------
@app.route("/edit")
def edit_page():
    data = safe_load_json(TAG_FILE)
    new_data = {k: v for k, v in data.items() if v.get("is_new")}
    return render_template("edit.html", data=new_data)

@app.route("/", methods=["GET", "POST"])
def upload():

    if request.method == "POST":

        files = request.files.getlist("images")
        if not files:
            return redirect(request.url)

        all_data = safe_load_json(TAG_FILE)
        known_faces = load_known_faces()

        for file in files:

            filename = os.path.basename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            image = face_recognition.load_image_file(path)
            faces = face_recognition.face_encodings(image)

            face_names = []

            for face in faces:
                best_match = None
                best_distance = 1.0

                for name, enc_list in known_faces.items():
                    for enc in enc_list:
                        dist = face_recognition.face_distance([np.array(enc)], face)[0]
                        if dist < best_distance:
                            best_distance = dist
                            best_match = name

                # ✅ safer threshold
                if best_distance < 0.45 and best_match:
                    face_names.append(best_match)

            tags, caption = get_tags(path)

            tags.extend(face_names)
            tags = list(set(tags))

            text = caption + " " + " ".join(tags)
            embedding = semantic_model.encode(text, normalize_embeddings=True).tolist()

            all_data[filename] = {
                "tags": tags,
                "caption": caption,
                "embedding": embedding,
                "is_new": True,
                "timestamp": time.time()
            }

        with open(TAG_FILE, "w") as f:
            json.dump(all_data, f, indent=4)

        return redirect(url_for("edit_page"))

    return render_template("index.html")

# باقي routes same as your code (UNCHANGED)

# ---------------- FINALIZE ----------------
@app.route("/finalize", methods=["POST"])
def finalize():

    data = safe_load_json(TAG_FILE)
    known_faces = load_known_faces()

    for img, info in data.items():

        if not info.get("is_new"):
            continue

        tags_input = request.form.get(f"tags_{img}", "")
        if tags_input:
            info["tags"] = [t.strip().lower() for t in tags_input.split(",") if t.strip()]

        face_name = request.form.get(f"face_{img}")

        if face_name:
            face_name = face_name.lower()
            path = os.path.join(UPLOAD_FOLDER, img)

            encs = face_recognition.face_encodings(
                face_recognition.load_image_file(path)
            )

            if encs:
                for enc in encs:
                    known_faces.setdefault(face_name, []).append(enc.tolist())
                info["tags"].append(face_name)

        text = info["caption"] + " " + " ".join(info["tags"])
        info["embedding"] = semantic_model.encode(text, normalize_embeddings=True).tolist()

        info["is_new"] = False

    save_known_faces(known_faces)

    with open(TAG_FILE, "w") as f:
        json.dump(data, f, indent=4)

    return redirect(url_for("gallery_view"))

# ---------------- GALLERY ----------------
@app.route("/gallery")
def gallery_view():
    data = safe_load_json(TAG_FILE)

    sorted_data = dict(sorted(
        data.items(),
        key=lambda x: x[1].get("timestamp", 0),
        reverse=True
    ))

    return render_template("gallery.html", tags=sorted_data, query="")

# ---------------- SEARCH ----------------
@app.route("/search", methods=["POST"])
def search():

    data = safe_load_json(TAG_FILE)

    raw_query = request.form.get("query", "").lower().strip()
    query_embedding = semantic_model.encode(raw_query, normalize_embeddings=True)

    results = {}

    stopwords = {"in","at","on","the","a","an","of","with","and",
                 "show","me","find","give","images","photos","pictures"}
    
    words = [w for w in raw_query.split() if w not in stopwords and len(w) > 2]

    for img, info in data.items():
        tags = [t.lower() for t in info.get("tags", [])]

        # ---------------- PRIORITY 1: STRICT AND (EXACT MATCH) ----------------
        if words:
            if all(w in tags for w in words):
                results[img] = info
                continue

        # ---------------- PRIORITY 2: STRICT PARTIAL AND ----------------
        # allows "yellow flower" to match "yellow flowers"
        if words:
            if all(any(w in tag for tag in tags) for w in words):
                results[img] = info
                continue

        # ---------------- PRIORITY 3: SEMANTIC (FALLBACK ONLY) ----------------
        sim = np.dot(query_embedding, np.array(info["embedding"]))
        if sim > 0.65:
            results[img] = info

    return render_template("gallery.html", tags=results, query=raw_query)
# ---------------- DELETE ----------------
@app.route("/delete_image", methods=["POST"])
def delete_image():

    data = request.get_json()
    img_name = data.get("img_name")

    path = os.path.join(UPLOAD_FOLDER, img_name)

    if os.path.exists(path):
        os.remove(path)

    all_data = safe_load_json(TAG_FILE)

    if img_name in all_data:
        del all_data[img_name]

    with open(TAG_FILE, "w") as f:
        json.dump(all_data, f, indent=4)

    return jsonify({"status": "success"})

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("🚀 Starting Flask app...")
    app.run(debug=True, use_reloader=False)