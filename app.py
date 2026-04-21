from flask import Flask, request, jsonify
from flask_cors import CORS
import spacy
import requests
import os

app = Flask(__name__)
CORS(app)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Hugging Face API
API_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-mnli"
HF_API_KEY = os.environ.get("HF_API_KEY")

headers = {
    "Authorization": f"Bearer {HF_API_KEY}"
}

labels = ["POCSO case", "Cyber crime", "Physical assault"]

# -------- ENTITY EXTRACTION --------
def extract_entities(text):
    doc = nlp(text)
    entities = {"PERSON": [], "DATE": [], "LOCATION": []}

    for ent in doc.ents:
        if ent.label_ == "PERSON":
            entities["PERSON"].append(ent.text)
        elif ent.label_ == "DATE":
            entities["DATE"].append(ent.text)
        elif ent.label_ in ["GPE", "LOC"]:
            entities["LOCATION"].append(ent.text)

    return entities


# -------- LAW DETECTION (HF API) --------
def detect_laws(text):
    payload = {
        "inputs": text,
        "parameters": {"candidate_labels": labels}
    }

    response = requests.post(API_URL, headers=headers, json=payload)
    result = response.json()

    laws = []

    if "labels" in result:
        top_label = result["labels"][0]

        if "POCSO" in top_label:
            laws.append("POCSO Act")
        if "Cyber" in top_label:
            laws.append("IT Act")
        if "Physical" in top_label:
            laws.append("BNS Section")

    return laws


# -------- MISSING EVIDENCE --------
def detect_missing(text):
    text = text.lower()
    missing = []

    if "medical" not in text:
        missing.append("Medical Evidence Missing")
    if "witness" not in text:
        missing.append("Witness Statement Missing")
    if "report" not in text:
        missing.append("Official Report Missing")

    return missing


# -------- GRAPH BUILDER --------
def build_graph(entities):
    nodes = []
    edges = []
    node_id = 1

    id_map = {}

    for person in entities["PERSON"]:
        nodes.append({
            "id": node_id,
            "label": person,
            "color": "red"
        })
        id_map[person] = node_id
        node_id += 1

    # Default nodes if none found
    if not nodes:
        nodes = [
            {"id": 1, "label": "Victim", "color": "green"},
            {"id": 2, "label": "Accused", "color": "red"}
        ]
        edges.append({"from": 1, "to": 2})
        return {"nodes": nodes, "edges": edges}

    ids = list(id_map.values())
    for i in range(len(ids) - 1):
        edges.append({"from": ids[i], "to": ids[i + 1]})

    return {"nodes": nodes, "edges": edges}


# -------- MAIN API --------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    text = data.get("text", "")

    entities = extract_entities(text)
    laws = detect_laws(text)
    missing = detect_missing(text)
    graph = build_graph(entities)

    return jsonify({
        "entities": entities,
        "laws": laws,
        "missing": missing,
        "graph": graph
    })


# -------- RUN --------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)