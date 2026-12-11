"""
Populate Qdrant with SciQA/ORKG entities and relations for semantic search.

This script:
1. Queries Virtuoso for ORKG resources (papers, contributions, research fields, etc.)
2. Extracts labels for embedding
3. Creates embeddings with the provider from config.toml (KIT or OpenRouter)
4. Uploads to Qdrant collections: sciqa-entities, sciqa-relations

Configuration:
- LIMIT: Set to an integer for testing, None for full run
- RESOURCES_ONLY: Set to True to skip classes

Run after loading 'ORKG RDF dump 14.02.2023.nt' into Virtuoso graph http://sciqa.org/kg
"""
import os
import sys
from tqdm import tqdm
from typing import List
from qdrant_client import QdrantClient, models
from SPARQLWrapper import SPARQLWrapper, JSON
from dotenv import load_dotenv, find_dotenv
from pathlib import Path

load_dotenv(find_dotenv())

# --- Configuration ---
VIRTUOSO_ENDPOINT = os.environ.get("AMA_VIRTUOSO_ENDPOINT", "http://127.0.0.1:8890/sparql")
SCIQA_GRAPH = "http://sciqa.org/kg"

COLLECTION_ENTITIES = "sciqa-entities"
COLLECTION_RELATIONS = "sciqa-relations"

VECTOR_DIMENSION = 4096
DISTANCE_MEASURE = models.Distance.COSINE
# BM25 sparse index for hybrid search. Collections are always created
# hybrid-capable; the runtime [retrieval].hybrid_enabled toggle decides
# whether the sparse branch is actually queried. Sparse vectors are computed
# SERVER-SIDE by Qdrant (>=1.15.2) from the Document objects in the upserts.
# Names must match ama_kbqa/retrieval/search.py.
BM25_SPARSE_VECTOR_NAME = "bm25"
BM25_MODEL = "Qdrant/bm25"

# --- Embedding provider: taken from config.toml ([llm].embedding_provider ->
# [<provider>].embedding_model), key from .env (KIT_API_KEY / OPENROUTER_API_KEY).
# kit.qwen3-embedding-8b (KIT) and qwen/qwen3-embedding-8b (OpenRouter) are the
# same model, so collections built with either one stay compatible.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ama_kbqa.config import (  # noqa: E402
    get_embedding_client, get_embedding_model_name, get_qdrant_host, get_qdrant_port,
)

EMBEDDING_MODEL = get_embedding_model_name()
openai_client = get_embedding_client()
QDRANT_HOST = get_qdrant_host()
QDRANT_PORT = get_qdrant_port()


sparql = SPARQLWrapper(VIRTUOSO_ENDPOINT)
sparql.setReturnFormat(JSON)


def _create_collection(client: QdrantClient, col_name: str) -> None:
    client.create_collection(
        collection_name=col_name,
        vectors_config=models.VectorParams(size=VECTOR_DIMENSION, distance=DISTANCE_MEASURE),
        sparse_vectors_config={
            BM25_SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def setup_collections(client: QdrantClient, resume: bool = False) -> bool:
    """Creates or recreates the Qdrant collections for SciQA/ORKG.

    With ``resume`` existing collections are kept (missing ones are created) and
    only points whose URI is not stored yet are embedded and uploaded later.

    Returns:
        True if setup should proceed, False if user cancelled.
    """
    collections = [COLLECTION_ENTITIES, COLLECTION_RELATIONS]
    if resume:
        for col_name in collections:
            if not client.collection_exists(collection_name=col_name):
                _create_collection(client, col_name)
                print(f"Created collection: {col_name}")
            else:
                print(f"Resuming collection: {col_name} ({client.get_collection(col_name).points_count} points)")
        return True

    # Check if any collections exist and have data
    existing_collections = []
    for col_name in collections:
        if client.collection_exists(collection_name=col_name):
            info = client.get_collection(col_name)
            point_count = info.points_count
            existing_collections.append((col_name, point_count))

    # Prompt user if collections exist with data
    if existing_collections:
        print("\n⚠️  Existing collections found:")
        for col_name, count in existing_collections:
            print(f"   - {col_name}: {count} vectors")

        response = input("\nOverwrite existing collections? [y/N]: ").strip().lower()
        if response != 'y':
            print("Cancelled.")
            return False

    # Create/recreate collections
    for col_name in collections:
        print(f"Setting up collection: {col_name}")

        if client.collection_exists(collection_name=col_name):
            client.delete_collection(collection_name=col_name)
            print(f"Deleted existing collection: {col_name}")

        _create_collection(client, col_name)
    print("Collections created successfully.")
    return True


def get_embeddings(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """Generates embeddings (provider from config.toml) with batching."""
    if not texts:
        return []

    all_embeddings = []
    total = len(texts)

    with tqdm(total=total, desc="Generating Embeddings", unit="vec") as pbar:
        for i in range(0, total, batch_size):
            batch = texts[i: i + batch_size]
            try:
                clean_batch = [t.replace("\n", " ") for t in batch]

                response = openai_client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=clean_batch,
                    encoding_format="float"
                )
                batch_embeddings = [data.embedding for data in response.data]
                all_embeddings.extend(batch_embeddings)
                pbar.update(len(batch))

            except Exception as e:
                print(f"\nError generating embeddings at index {i}: {e}")
                sys.exit(1)

    return all_embeddings


def query_sparql(query: str) -> list:
    """Execute SPARQL query and return results."""
    sparql.setQuery(query)
    try:
        results = sparql.query().convert()
        return results["results"]["bindings"]
    except Exception as e:
        print(f"SPARQL error: {e}")
        return []


def extract_resources(limit: int = None) -> List[dict]:
    """Extract all resources with labels from ORKG."""
    print("\n--- Extracting ORKG Resources ---")

    limit_clause = f"LIMIT {limit}" if limit else ""

    query = f"""
    SELECT DISTINCT ?resource ?label ?type
    FROM <{SCIQA_GRAPH}>
    WHERE {{
        ?resource <http://www.w3.org/2000/01/rdf-schema#label> ?label .
        OPTIONAL {{ ?resource a ?type }}
        FILTER(STRSTARTS(STR(?resource), "http://orkg.org/orkg/resource/"))
    }}
    {limit_clause}
    """

    results = query_sparql(query)
    resources = []
    seen = set()

    for r in results:
        uri = r["resource"]["value"]
        if uri in seen:
            continue
        seen.add(uri)

        # Determine node type from class URI
        type_uri = r.get("type", {}).get("value", "")
        if "Paper" in type_uri:
            node_type = "paper"
        elif "Author" in type_uri:
            node_type = "author"
        elif "Contribution" in type_uri:
            node_type = "contribution"
        elif "ResearchField" in type_uri:
            node_type = "research_field"
        elif "Venue" in type_uri:
            node_type = "venue"
        elif "Problem" in type_uri:
            node_type = "problem"
        elif "Comparison" in type_uri:
            node_type = "comparison"
        else:
            node_type = "resource"

        resources.append({
            "uri": uri,
            "name": r["label"]["value"],
            "type": node_type,
            "class_uri": type_uri
        })

    print(f"Found {len(resources)} resources")
    return resources


def extract_classes(limit: int = None) -> List[dict]:
    """Extract ORKG classes."""
    print("\n--- Extracting ORKG Classes ---")

    limit_clause = f"LIMIT {limit}" if limit else ""

    query = f"""
    SELECT DISTINCT ?class ?label
    FROM <{SCIQA_GRAPH}>
    WHERE {{
        ?class a <http://www.w3.org/2002/07/owl#Class> .
        ?class <http://www.w3.org/2000/01/rdf-schema#label> ?label .
        FILTER(STRSTARTS(STR(?class), "http://orkg.org/orkg/class/"))
    }}
    {limit_clause}
    """

    results = query_sparql(query)
    classes = []

    for r in results:
        classes.append({
            "uri": r["class"]["value"],
            "name": r["label"]["value"],
            "type": "class"
        })

    print(f"Found {len(classes)} classes")
    return classes


def extract_predicates(limit: int = None) -> List[dict]:
    """Extract ORKG predicates/properties."""
    print("\n--- Extracting ORKG Predicates ---")

    limit_clause = f"LIMIT {limit}" if limit else ""

    query = f"""
    SELECT DISTINCT ?predicate ?label
    FROM <{SCIQA_GRAPH}>
    WHERE {{
        ?predicate a <http://orkg.org/orkg/class/Predicate> .
        ?predicate <http://www.w3.org/2000/01/rdf-schema#label> ?label .
    }}
    {limit_clause}
    """

    results = query_sparql(query)
    predicates = []

    for r in results:
        predicates.append({
            "uri": r["predicate"]["value"],
            "name": r["label"]["value"],
            "type": "predicate"
        })

    print(f"Found {len(predicates)} predicates")
    return predicates


def _stored_uris(client: QdrantClient, collection: str) -> tuple[set, int]:
    """URIs already stored in ``collection`` and the next free point id."""
    uris, max_id, offset = set(), -1, None
    while True:
        pts, offset = client.scroll(collection, limit=10_000, offset=offset,
                                    with_payload=["uri"], with_vectors=False)
        for p in pts:
            uris.add((p.payload or {}).get("uri"))
            max_id = max(max_id, int(p.id))
        if offset is None:
            return uris, max_id + 1


def _embed_and_upload(client: QdrantClient, collection: str, items: List[dict], payload_fn,
                      chunk: int = 2000) -> None:
    """Embed ``items`` (by their "name") and upload them chunk by chunk.

    Items whose URI is already in the collection are skipped, and every chunk is
    uploaded before the next one is embedded, so an interrupted run resumes where
    it stopped (``--resume``) instead of starting over.
    """
    done, next_id = _stored_uris(client, collection)
    todo = [it for it in items if it["uri"] not in done]
    print(f"'{collection}': {len(items) - len(todo)} of {len(items)} already stored, {len(todo)} to embed")
    for start in range(0, len(todo), chunk):
        part = todo[start: start + chunk]
        vectors = get_embeddings([it["name"] for it in part])
        points = [
            models.PointStruct(
                id=next_id + start + j,
                # "" addresses the unnamed default dense vector; the BM25
                # sparse vector is inferred server-side from the name text.
                vector={
                    "": vectors[j],
                    BM25_SPARSE_VECTOR_NAME: models.Document(text=it["name"], model=BM25_MODEL),
                },
                payload=payload_fn(it),
            )
            for j, it in enumerate(part)
        ]
        for b in range(0, len(points), 500):
            client.upload_points(collection_name=collection, points=points[b: b + 500], wait=True)
        print(f"  uploaded {min(start + chunk, len(todo))}/{len(todo)}")


def process_entities(client: QdrantClient, entities: List[dict]):
    """Embed and upload entities to Qdrant."""
    if not entities:
        print("No entities to process.")
        return

    print(f"\n--- Processing {len(entities)} entities ---")
    _embed_and_upload(client, COLLECTION_ENTITIES, entities, lambda e: {
        "uri": e["uri"],
        "name": e["name"],
        "node_type": e["type"],
        "class_uri": e.get("class_uri", ""),
    })

def process_relations(client: QdrantClient, relations: List[dict]):
    """Embed and upload relations/predicates to Qdrant."""
    if not relations:
        print("No relations to process.")
        return

    print(f"\n--- Processing {len(relations)} relations ---")
    _embed_and_upload(client, COLLECTION_RELATIONS, relations, lambda r: {
        "uri": r["uri"],
        "predicate": r["name"],
        "type": "relation_schema",
    })

def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--resume", action="store_true",
                    help="keep existing collections and only add resources that are not stored yet")
    args = ap.parse_args()
    # Configuration - modify these as needed
    LIMIT = None           # Set to an integer (e.g., 1000) for testing, None for full run
    RESOURCES_ONLY = False  # Set to True to skip classes

    # 1. Connect to Qdrant
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        client.get_collections()
        print(f"Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        return

    # 2. Setup collections (with overwrite prompt)
    if not setup_collections(client, resume=args.resume):
        return

    # 3. Extract entities from Virtuoso
    all_entities = []

    # Resources (papers, contributions, research fields, etc.)
    resources = extract_resources(limit=LIMIT)
    all_entities.extend(resources)

    # Classes (optional)
    if not RESOURCES_ONLY:
        classes = extract_classes(limit=LIMIT)
        all_entities.extend(classes)

    # 4. Extract predicates (relations)
    predicates = extract_predicates(limit=LIMIT)

    # 5. Process and upload
    process_entities(client, all_entities)
    process_relations(client, predicates)

    print("\n--- SciQA Vector Population Complete ---")
    print(f"Total entities: {len(all_entities)}")
    print(f"Total relations: {len(predicates)}")


if __name__ == "__main__":
    main()
