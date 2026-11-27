from src.vector_database import search
from src.llm_client import generate_answer
from src.config import TOP_K, SCORE_THRESHOLD


def answer_question(
    question: str,
    top_k: int = TOP_K,
    category: str | None = None,
    score_threshold: float = SCORE_THRESHOLD,
) -> dict:
    retrieved = search(
        query=question,
        limit=top_k,
        category=category,
        score_threshold=score_threshold,
    )

    if not retrieved:
        return {
            "answer": (
                "I could not find any relevant passages in the university knowledge base "
                "for your question. Try rephrasing or selecting 'All' categories."
            ),
            "sources": [],
        }

    context = "\n\n---\n\n".join(
        f"Document: {item.get('title', 'Unknown')} | Section: {item.get('section', 'N/A')} "
        f"| Source: {item.get('source', 'unknown')}\n{item.get('text', '')}"
        for item in retrieved
    )
    answer = generate_answer(question, context)
    return {"answer": answer, "sources": retrieved}
