"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk
import truststore
truststore.inject_into_ssl()

MODEL = "gpt-4o-mini"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)




def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Same prompt and same Answer structure, sent to OpenAI instead of Claude."""
    from types import SimpleNamespace
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    completion = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"},
        ],
        response_format=Answer,
    )
    u = completion.usage
    usage = SimpleNamespace(input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens)
    return completion.choices[0].message.parsed, usage

def _normalize(text: str) -> str:
    """Collapse every run of spaces/newlines/tabs into a single space."""
    return " ".join(text.split())


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    texts = {c.id: _normalize(c.text) for c in chunks}   # מזהה קטע -> טקסט מנורמל

    bad = []
    for citation in answer.citations:
        chunk_text = texts.get(citation.chunk_id)        # None אם הקטע לא נשלח
        quote = _normalize(citation.quote)
        if chunk_text is None or not quote or quote not in chunk_text:
            bad.append(citation)
    return bad