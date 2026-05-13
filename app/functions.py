import json
import os


def get_data_path(filename: str) -> str:
    """
    Build a path like: app/data/<filename>
    Works regardless of where the script is run from.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, "data", filename)


def load_summaries(filename: str = "full_summaries.json") -> dict:
    path = get_data_path(filename)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load once at startup
FULL_SUMMARIES = load_summaries()


def get_full_summary_by_title(title: str) -> dict:
    normalized = title.strip().lower()

    # exact match
    for book_title, summary in FULL_SUMMARIES.items():
        if book_title.lower() == normalized:
            return {
                "found": True,
                "title": book_title,
                "full_summary": summary,
            }

    # partial match fallback
    for book_title, summary in FULL_SUMMARIES.items():
        if normalized in book_title.lower():
            return {
                "found": True,
                "title": book_title,
                "full_summary": summary,
            }

    return {
        "found": False,
        "title": title,
        "full_summary": "No full summary found."
    }