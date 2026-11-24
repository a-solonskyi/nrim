"""Help texts of the Neon Player plugin (development plan 4a): one source for the UI and the docs."""

from pathlib import Path

from neon_rim.help_texts import DOCS, HELP, help_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_docs_page_matches_help_texts():
    # regenerate with: python -m neon_rim.help_texts > docs/plugin_help.md
    assert (ROOT / "docs" / "plugin_help.md").read_text() == help_markdown()


def test_help_texts_and_doc_links():
    assert all(title and len(text) > 80 for title, text in HELP.values())
    assert all((ROOT / "docs" / name).is_file() for name in DOCS)
    md = help_markdown({"method.md": "file:///x/method.md"})
    assert "[method.md](file:///x/method.md)" in md and "`docs/output_format.md`" in md
