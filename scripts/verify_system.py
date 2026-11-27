"""Quick verification script to test Embeddings, Qdrant Search, and LLM Connectivity."""
from src.embeddings import embed_text, get_vector_size
from src.vector_database import search, get_collection_stats
from src.llm_client import simple_completion
from src.rag_pipeline import answer_question


def main():
    print("1. Testing Embeddings...")
    vec = embed_text("scholarship GPA requirements")
    print(f"   OK - Vector dimension: {len(vec)} (expected {get_vector_size()})")

    print("2. Testing Qdrant Collection...")
    stats = get_collection_stats()
    print(f"   OK - Stats: {stats}")

    print("3. Testing Vector Search...")
    hits = search("What is the minimum GPA to maintain a scholarship?", limit=2)
    for h in hits:
        print(f"   Hit ({h['score']}): {h['title']} -> {h['section']}")

    print("4. Testing Direct LLM Client...")
    reply = simple_completion("Reply with exactly: LLM_OK")
    print(f"   OK - LLM replied: {reply.strip()}")

    print("5. Testing Full RAG Pipeline...")
    res = answer_question("What is the deadline for submitting an exam grade appeal?")
    print(f"   Answer: {res['answer'][:250]}...")
    print(f"   Sources retrieved: {len(res['sources'])}")


if __name__ == "__main__":
    main()
