import json
import os
from docx import Document


def extract_summaries_from_docx(docx_path: str) -> dict:
    doc = Document(docx_path)
    summaries = {}

    current_title = None
    current_summary_lines = []

    for para in doc.paragraphs:
        text = para.text.strip()

        if not text:
            continue

        if text.startswith("Title:"):
            if current_title and current_summary_lines:
                summaries[current_title] = " ".join(current_summary_lines).strip()

            current_title = text.replace("Title:", "", 1).strip()
            current_summary_lines = []
        else:
            current_summary_lines.append(text)

    if current_title and current_summary_lines:
        summaries[current_title] = " ".join(current_summary_lines).strip()

    return summaries


def save_summaries_to_json(summaries: dict, json_path: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    docx_file = os.path.join("app", "data", "book_summaries.docx")
    json_file = os.path.join("app", "data", "full_summaries.json")

    summaries = extract_summaries_from_docx(docx_file)
    save_summaries_to_json(summaries, json_file)

    print(f"Saved {len(summaries)} summaries to {json_file}")