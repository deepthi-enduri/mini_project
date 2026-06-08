@app.route("/review_tags", methods=["GET", "POST"])
def review_tags():

    if not os.path.exists(TAG_FILE):
        return redirect(url_for("gallery_view"))

    with open(TAG_FILE, "r") as f:
        data = json.load(f)

    if request.method == "POST":

        img_name = request.form.get("img_name")
        action = request.form.get("action")

        if img_name in data:

            # ✅ MODIFY TAGS
            if action == "modify":
                new_tags = request.form.get("tags").lower().split(",")
                new_tags = [t.strip() for t in new_tags if t.strip()]

                data[img_name]["tags"] = new_tags

            # ✅ ADD TAG
            elif action == "add":
                new_tag = request.form.get("new_tag").strip().lower()

                if new_tag and new_tag not in data[img_name]["tags"]:
                    data[img_name]["tags"].append(new_tag)

        # 🔁 update embedding after change
        for img in data:
            text = data[img]["caption"] + " " + " ".join(data[img]["tags"])
            data[img]["embedding"] = semantic_model.encode(
                text, normalize_embeddings=True
            ).tolist()

        with open(TAG_FILE, "w") as f:
            json.dump(data, f, indent=4)

        return redirect(url_for("review_tags"))

    return render_template("review_tags.html", data=data)