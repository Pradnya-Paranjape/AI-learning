"""
Load recipes.csv into ChromaDB and answer questions via RAG (Chroma + Groq).

Run:
  python AI-learning/assignments/rag.py serve
  python AI-learning/assignments/rag.py ingest --limit 1000
  python AI-learning/assignments/rag.py ingest --reset

Requires GROQ_API_KEY for serve.
"""

import argparse
import csv
import html
import os
import re
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from flask import Flask, request
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

CSV_PATH = Path(__file__).resolve().parent / "recipes.csv"
DATA_DIR = Path(__file__).resolve().parent / "chroma_data"
COLLECTION_NAME = "recipies_full"
BATCH_SIZE = 200
DEFAULT_RESULTS = 5
DOCUMENT_PREVIEW_LEN = 300

_C_LIST_RE = re.compile(r'"((?:[^"]|"")*)"')

CUISINES = {
    "Indian",
    "Italian",
    "Mexican",
    "Asian",
    "Greek",
    "French",
    "Chinese",
    "Japanese",
    "Thai",
    "Korean",
    "Mediterranean",
    "European",
    "American",
    "Southern",
    "Cajun",
    "Creole",
    "Spanish",
    "Portuguese",
    "German",
    "British",
    "Irish",
    "Vietnamese",
    "Caribbean",
}

MEAL_TYPES = {
    "Breakfast",
    "Brunch",
    "Lunch",
    "Dinner",
    "Dessert",
    "Soup",
    "Salad",
    "Appetizer",
    "Snack",
    "Beverage",
    "Side",
}

SYSTEM_PROMPT = (
    "You are a recipe assistant. Use only the retrieved recipes provided in the context. "
    "If the context does not contain enough information to answer the question, say so. "
    "Do not invent recipes or ingredients. Keep answers concise and practical."
)

_rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Retrieved recipes:\n{context}\n\nQuestion: {question}",
        ),
    ]
)
_rag_chain = None


def get_rag_chain():
    global _rag_chain
    if _rag_chain is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return None
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=api_key,
            temperature=0.2,
            max_tokens=500,
        )
        _rag_chain = _rag_prompt | llm
    return _rag_chain

app = Flask(__name__)
_collection = None


def parse_c_list(value: str) -> list[str]:
    if not value or value.strip() in ("", "NA"):
        return []
    text = value.strip()
    if text.startswith("c(") and text.endswith(")"):
        text = text[2:-1]
    return [part.replace('""', '"') for part in _C_LIST_RE.findall(text)]


def infer_cuisine(keywords: list[str]) -> str:
    for keyword in keywords:
        if keyword in CUISINES:
            return keyword
    return "unknown"


def infer_type(keywords: list[str], category: str) -> str:
    for keyword in keywords:
        if keyword in MEAL_TYPES:
            return keyword.lower()
    return category or "unknown"


def safe_float(value: str) -> float:
    if not value or value.strip() in ("", "NA"):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def safe_int(value: str) -> int:
    if not value or value.strip() in ("", "NA"):
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0


def row_to_chroma(row: dict) -> tuple[str, str, dict]:
    recipe_id = safe_int(row["RecipeId"])
    name = (row.get("Name") or "").strip()
    category = (row.get("RecipeCategory") or "").strip()
    keywords = parse_c_list(row.get("Keywords", ""))
    ingredients = parse_c_list(row.get("RecipeIngredientParts", ""))
    steps = parse_c_list(row.get("RecipeInstructions", ""))
    description = (row.get("Description") or "").strip()

    metadata = {
        "name": name,
        "cuisine": infer_cuisine(keywords),
        "type": infer_type(keywords, category),
        "recipe_id": recipe_id,
        "category": category,
        "rating": safe_float(row.get("AggregatedRating", "")),
    }

    document = (
        f"{name}. Category: {category}. "
        f"Tags: {', '.join(keywords)}. "
        f"Ingredients: {', '.join(ingredients)}. "
        f"Instructions: {' '.join(steps)}. "
        f"{description}"
    )

    doc_id = f"recipe-{recipe_id}"
    return doc_id, document, metadata


def iter_recipes(path: Path, limit: int | None):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            yield row


def flush_batch(collection, ids: list[str], documents: list[str], metadatas: list[dict]):
    if not ids:
        return
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    ids.clear()
    documents.clear()
    metadatas.clear()


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(DATA_DIR))
        _collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def ingest(limit: int | None, reset: bool) -> None:
    client = chromadb.PersistentClient(path=str(DATA_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except NotFoundError:
            pass

    global _collection
    _collection = client.get_or_create_collection(name=COLLECTION_NAME)
    collection = _collection

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    total = 0

    for row in iter_recipes(CSV_PATH, limit):
        doc_id, document, metadata = row_to_chroma(row)
        ids.append(doc_id)
        documents.append(document)
        metadatas.append(metadata)
        total += 1

        if len(ids) >= BATCH_SIZE:
            flush_batch(collection, ids, documents, metadatas)

    flush_batch(collection, ids, documents, metadatas)
    print(f"Inserted {total} recipes. Collection count: {collection.count()}")


def search_recipes(query: str, n_results: int = DEFAULT_RESULTS) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas"],
    )

    matches = []
    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        matches.append(
            {
                "name": metadata.get("name", ""),
                "cuisine": metadata.get("cuisine", ""),
                "type": metadata.get("type", ""),
                "category": metadata.get("category", ""),
                "rating": metadata.get("rating", 0),
                "document": document,
            }
        )
    return matches


def format_context(matches: list[dict]) -> str:
    if not matches:
        return "No recipes were found in the database for this query."

    parts = []
    for index, match in enumerate(matches, start=1):
        parts.append(
            f"Recipe {index}:\n"
            f"Name: {match['name']}\n"
            f"Cuisine: {match['cuisine']}\n"
            f"Type: {match['type']}\n"
            f"Rating: {match['rating']}\n"
            f"Details: {match['document']}"
        )
    return "\n\n".join(parts)


def generate_rag_answer(user_query: str, context: str) -> str:
    chain = get_rag_chain()
    if chain is None:
        return "GROQ_API_KEY is not set. Export it to use the recipe assistant."

    response = chain.invoke({"context": context, "question": user_query})
    return response.content


def truncate_document(text: str) -> str:
    if len(text) > DOCUMENT_PREVIEW_LEN:
        return text[:DOCUMENT_PREVIEW_LEN] + "..."
    return text


def render_results_table(matches: list[dict]) -> str:
    if not matches:
        return "<p>No results. Run ingest first or try another query.</p>"

    rows = ""
    for match in matches:
        rows += f"""
        <tr>
          <td>{html.escape(str(match["name"]))}</td>
          <td>{html.escape(str(match["cuisine"]))}</td>
          <td>{html.escape(str(match["type"]))}</td>
          <td>{html.escape(str(match["category"]))}</td>
          <td>{html.escape(str(match["rating"]))}</td>
          <td>{html.escape(truncate_document(match["document"]))}</td>
        </tr>
        """

    return f"""
    <table>
      <thead>
        <tr>
          <th>Name</th>
          <th>Cuisine</th>
          <th>Type</th>
          <th>Category</th>
          <th>Rating</th>
          <th>Document</th>
        </tr>
      </thead>
      <tbody>
        {rows}
      </tbody>
    </table>
    """


def render_answer(answer: str) -> str:
    if not answer:
        return ""
    return f"""
  <h2>Answer</h2>
  <pre class="answer">{html.escape(answer)}</pre>
  """


@app.route("/", methods=["GET", "POST"])
def home():
    query = request.form.get("query", "").strip()
    matches = search_recipes(query) if query else []
    answer = ""
    if query:
        context = format_context(matches)
        answer = generate_rag_answer(query, context)
    escaped_query = html.escape(query)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Recipe RAG</title>
  <style>
    body {{
      font-family: system-ui, sans-serif;
      max-width: 1200px;
      margin: 2rem auto;
      padding: 0 1rem;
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
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 1rem;
    }}
    th, td {{
      border: 1px solid #e5e7eb;
      padding: 0.6rem;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f1f5f9;
    }}
    td:last-child {{
      max-width: 420px;
    }}
    .answer {{
      white-space: pre-wrap;
      word-wrap: break-word;
      background: #f8fafc;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 1rem;
      line-height: 1.6;
    }}
  </style>
</head>
<body>
  <h1>Recipe RAG</h1>
  <form method="post">
    <input
      name="query"
      value="{escaped_query}"
      placeholder="e.g. spicy Indian chicken dinner"
      autofocus
    >
    <button type="submit">Ask</button>
  </form>
  {render_answer(answer)}
  <h2>Retrieved recipes</h2>
  {render_results_table(matches)}
</body>
</html>"""


def serve(host: str, port: int) -> None:
    get_collection()
    app.run(host=host, port=port, debug=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Load recipes.csv into ChromaDB")
    ingest_parser.add_argument("--limit", type=int, default=None)
    ingest_parser.add_argument("--reset", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="Run RAG UI")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)

    args = parser.parse_args()

    if args.command == "ingest":
        ingest(limit=args.limit, reset=args.reset)
    else:
        serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
