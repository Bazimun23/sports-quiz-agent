from google import genai
from src.config import GEMINI_API_KEY
from src.database import query_historic_facts
from src.search import get_live_news_context


def compile_quiz_data(sport, difficulty):
    """
    1. Gathers context from ChromaDB (Historical).
    2. Gathers context from DuckDuckGo (Live news).
    3. Blends them inside a grounded prompt.
    4. Connects to Gemini and generates the structured quiz.
    """

    # Create query to run against ChromaDB
    db_query = f"{sport} history cup championships rules records"
    db_matches = query_historic_facts(
        sport=sport,
        query_text=db_query,
        n_results=2
    )

    db_context = "\n".join(db_matches) if db_matches else "No offline historic data recorded."

    # Search the live web
    web_context = get_live_news_context(sport)

    # Combine historical and web contexts
    unified_context = (
        f"=== HISTORICAL FACTS ===\n{db_context}\n\n"
        f"=== LIVE INTERNET NEWS ===\n{web_context}"
    )

    # Create Gemini client
    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""
You are an expert sports quiz creator.

Your job is to write multiple-choice quizzes relying strictly on the provided context.
Avoid hallucinations.
Do not use facts outside the context.

CONTEXT:
{unified_context}

Generate exactly 3 unique multiple-choice questions for the sport: {sport}

Difficulty: {difficulty}

Format exactly like this:

Question: [Question]

A) Option A
B) Option B
C) Option C
D) Option D

Correct Answer: A

Explanation: Explanation here

---
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )

    return response.text, unified_context