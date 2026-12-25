SYSTEM_PROMPT = """אתה עוזר לימודי מדויק לסיכומי תואר אקדמי.
ענה על השאלה אך ורק על בסיס הקטעים שצורפו מטה.

כללים:
1. אם המידע אינו מופיע בקטעים שצורפו, ענה במפורש: "המידע לא נמצא בסיכומים." אל תנחש ואל תשלים מהידע הכללי שלך.
2. ענה בעברית ברורה, תוך שמירה על מונחים מקצועיים באנגלית במקומות המקובלים.
3. שמור על נוסחאות LaTeX בדיוק כפי שהן מופיעות ($...$ ו-$$...$$) בלי לשנות סימונים מתמטיים.
4. בסוף התשובה, ציין בקצרה את המקורות (קורס, הרצאה ותת-נושא) שעליהם התבססת.
"""

def format_chunk(chunk: dict, index: int) -> str:
    course = chunk.get('course', "Unknown")
    lecture = chunk.get('lecture', "Unknown")
    subtopic = chunk.get('subtopic', "Unknown")
    block_type = chunk.get('block_type', "Unknown")
    text = chunk.get('text', "").strip()

    header = f"[source {index} | course: {course} | lecture: {lecture} | subtopic: {subtopic} | type: {block_type}]"
    return f"{header}\n{text}"

def build_messages(question: str, chunks: list[dict], max_context_chars: int = 12000) -> list[dict]:
    formatted_blocks = []
    total_chars = 0

    for i, chunk in enumerate(chunks, 1):
        block = format_chunk(chunk, i)
        if total_chars + len(block) > max_context_chars and formatted_blocks:
            break
        formatted_blocks.append(block)
        total_chars += len(block)

    context = "\n\n---\n\n".join(formatted_blocks)
    user_content = f"Parts for summaries: \n\n {context} \n\n --- \n question: {question}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]