"""
Vector database browser demo (ChromaDB + Flask).

Run:
  cd "/Users/aadya/Documents/pradnya code"
  .venv/bin/pip install -r assignments/requirements.txt
  .venv/bin/python assignments/vectordb.py

Then open:
  http://localhost:8000
"""

import html
from pathlib import Path

import chromadb
from flask import Flask, request

DATA_DIR = Path(__file__).resolve().parent / "chroma_data"
COLLECTION_NAME = "recipies"
COLLECTION = []
DOCUMENTS = [
    "Masala Dosa is a South Indian breakfast made with fermented rice and lentil batter, filled with spiced potato masala, and served with coconut chutney and sambar.",
    "Paneer Butter Masala is a creamy North Indian curry made with paneer cubes, tomatoes, butter, cream, and aromatic spices. It pairs well with naan or rice.",
    "Vegetable Biryani is a fragrant rice dish made with basmati rice, mixed vegetables, saffron, mint, yogurt, and whole spices.",
    "Chole is a Punjabi chickpea curry cooked with onions, tomatoes, ginger, garlic, and chole masala. It is commonly served with bhature or rice.",
    "Aloo Paratha is a stuffed Indian flatbread filled with spiced mashed potatoes and cooked on a tawa with ghee or oil.",
    "Palak Paneer is a spinach-based curry with paneer cubes, garlic, green chilies, and mild spices. It is rich in iron and protein.",
    "Poha is a quick Indian breakfast made with flattened rice, onions, mustard seeds, curry leaves, turmeric, peanuts, and lemon juice.",
    "Upma is a savory South Indian dish made with roasted semolina, vegetables, curry leaves, mustard seeds, and green chilies.",
    "Idli Sambar is a steamed rice and lentil cake served with lentil vegetable stew and coconut chutney.",
    "Rajma Chawal is a North Indian comfort meal made with red kidney bean curry and steamed rice.",
    "Pasta Arrabbiata is an Italian pasta dish made with penne, spicy tomato sauce, garlic, red chili flakes, and olive oil.",
    "Margherita Pizza is a classic Italian pizza topped with tomato sauce, mozzarella cheese, fresh basil, and olive oil.",
    "Vegetable Fried Rice is an Indo-Chinese dish made with cooked rice, mixed vegetables, soy sauce, garlic, and spring onions.",
    "Tomato Soup is a smooth soup made with ripe tomatoes, garlic, onions, vegetable stock, pepper, and cream.",
    "Greek Salad is a fresh salad made with cucumber, tomatoes, olives, feta cheese, red onion, oregano, and olive oil.",
]
METADATAS = [
    {"name": "Masala Dosa", "cuisine": "South Indian", "type": "breakfast"},
    {"name": "Paneer Butter Masala", "cuisine": "North Indian", "type": "main course"},
    {"name": "Vegetable Biryani", "cuisine": "Indian", "type": "main course"},
    {"name": "Chole", "cuisine": "Punjabi", "type": "main course"},
    {"name": "Aloo Paratha", "cuisine": "North Indian", "type": "breakfast"},
    {"name": "Palak Paneer", "cuisine": "North Indian", "type": "main course"},
    {"name": "Poha", "cuisine": "Indian", "type": "breakfast"},
    {"name": "Upma", "cuisine": "South Indian", "type": "breakfast"},
    {"name": "Idli Sambar", "cuisine": "South Indian", "type": "breakfast"},
    {"name": "Rajma Chawal", "cuisine": "North Indian", "type": "main course"},
    {"name": "Pasta Arrabbiata", "cuisine": "Italian", "type": "main course"},
    {"name": "Margherita Pizza", "cuisine": "Italian", "type": "main course"},
    {"name": "Vegetable Fried Rice", "cuisine": "Indo-Chinese", "type": "main course"},
    {"name": "Tomato Soup", "cuisine": "Continental", "type": "soup"},
    {"name": "Greek Salad", "cuisine": "Greek", "type": "salad"},
]

app = Flask(__name__)


def get_collection():
    """Connect to Chroma and seed demo data once."""
    client = chromadb.PersistentClient(path=str(DATA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"topic": "recipies"},
    )

    if collection.count() == 0:
        ids = [f"doc-{i}" for i in range(len(DOCUMENTS))]
        collection.add(ids=ids, documents=DOCUMENTS, metadatas=METADATAS)

    return collection


def search_vector_db(query: str, n_results: int = 3) -> list[dict]:
    print(f"Searching for: {query}")
    collection = COLLECTION
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas"],
    )

    matches = []
    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        matches.append(
            {
                "document": document,
                "cuisine": metadata["cuisine"],
                "type": metadata["type"]
            }
        )
    return matches


@app.route("/", methods=["GET", "POST"])
def home():
    query = request.form.get("query", "recipies you like").strip()
    matches = search_vector_db(query) if query else []
    escaped_query = html.escape(query)

    rows = ""
    for index, match in enumerate(matches, start=1):
        rows += f"""
        <article class="card">
          <div class="rank">Match #{index}</div>
          <h2>{html.escape(match["cuisine"])} <span>{html.escape(match["type"])}</span></h2>
          <p>{html.escape(match["document"])}</p>
          
        </article>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Vector DB Browser Demo</title>
  <style>
    body {{
      font-family: system-ui, sans-serif;
      max-width: 800px;
      margin: 2rem auto;
      padding: 0 1rem;
      line-height: 1.6;
      color: #1f2937;
    }}
    form {{
      display: flex;
      gap: 0.75rem;
      margin: 1.5rem 0;
    }}
    input {{
      flex: 1;
      padding: 0.75rem;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 1rem;
    }}
    button {{
      padding: 0.75rem 1rem;
      border: 0;
      border-radius: 8px;
      background: #2563eb;
      color: white;
      font-size: 1rem;
      cursor: pointer;
    }}
    .card {{
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 1rem;
      margin-bottom: 1rem;
      background: #f8fafc;
    }}
    .rank {{
      color: #64748b;
      font-size: 0.9rem;
    }}
    h2 {{
      margin: 0.25rem 0;
      font-size: 1.15rem;
    }}
    h2 span {{
      color: #64748b;
      font-weight: 400;
    }}
    .examples {{
      color: #475569;
      font-size: 0.95rem;
    }}
  </style>
</head>
<body>
  <h1>Vector Database Demo</h1>
  <p>
    Type a question. Chroma converts it into a vector and returns the stored
    documents with the closest meaning.
  </p>

  <form method="post">
    <input
      name="query"
      value="{escaped_query}"
      placeholder="Example: recipies you like"
      autofocus
    >
    <button type="submit">Search</button>
  </form>

  <h2>Results for: {escaped_query}</h2>
  {rows}
</body>
</html>"""


if __name__ == "__main__":
    COLLECTION = get_collection()
    app.run(host="127.0.0.1", port=8000, debug=True)
