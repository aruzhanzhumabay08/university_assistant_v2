from uuid import uuid5, NAMESPACE_URL
from qdrant_client import QdrantClient, models
from src.config import QDRANT_URL, COLLECTION, SCORE_THRESHOLD
from src.embeddings import embed_texts, embed_text, get_vector_size


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def ensure_collection(recreate: bool = False) -> QdrantClient:
    db = get_client()
    vector_size = get_vector_size()
    exists = db.collection_exists(COLLECTION)

    if recreate and exists:
        db.delete_collection(COLLECTION)
        exists = False

    if not exists:
        db.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    return db


def upsert_documents(documents: list[dict], recreate: bool = False) -> int:
    if not documents:
        print("No supported documents found.")
        return 0

    db = ensure_collection(recreate=recreate)
    vectors = embed_texts([d["text"] for d in documents])

    points = []
    for vector, document in zip(vectors, documents):
        # Deterministic UUID prevents duplicate chunks on re-ingestion
        point_key = f"{document['source']}::{document['chunk_index']}"
        point_id = str(uuid5(NAMESPACE_URL, point_key))
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=document,
            )
        )

    db.upsert(collection_name=COLLECTION, points=points)
    print(f"Uploaded {len(points)} chunks to collection '{COLLECTION}'.")
    return len(points)


def get_collection_stats() -> dict:
    db = get_client()
    if not db.collection_exists(COLLECTION):
        return {"exists": False, "points_count": 0, "categories": []}
    info = db.get_collection(COLLECTION)
    points_count = info.points_count or 0
    categories = set()
    if points_count > 0:
        records, _ = db.scroll(
            collection_name=COLLECTION,
            limit=200,
            with_payload=["category"],
            with_vectors=False,
        )
        for rec in records:
            cat = (rec.payload or {}).get("category")
            if cat:
                categories.add(cat)
    return {
        "exists": True,
        "points_count": points_count,
        "categories": sorted(categories),
    }


def search(
    query: str,
    limit: int = 5,
    category: str | None = None,
    score_threshold: float = SCORE_THRESHOLD,
) -> list[dict]:
    db = get_client()
    query_vector = embed_text(query)

    query_filter = None
    if category and category != "All":
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            ]
        )

    result = db.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        score_threshold=score_threshold,
        with_payload=True,
    )
    return [
        {**(point.payload or {}), "score": round(float(point.score), 4)}
        for point in result.points
    ]
