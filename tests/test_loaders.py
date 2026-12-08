import pytest
from helpers import make_docx, make_pdf

from qa.chunking import chunk_text
from qa.loaders import load_documents, read_document, safe_name


def test_reads_pdf_text(tmp_path):
    path = make_pdf(tmp_path / "report.pdf", "Revenue grew 12 percent in 2025")
    assert "Revenue grew 12 percent in 2025" in read_document(path)


def test_reads_docx_with_headings_and_tables(tmp_path):
    path = make_docx(
        tmp_path / "policy.docx",
        "Leave Policy",
        "Sick leave",
        ["You can take 3 sick days without a note."],
        table=[["Level", "Days"], ["Junior", "20"]],
    )
    text = read_document(path)
    assert text.startswith("# Leave Policy")
    assert "## Sick leave" in text
    assert "Junior, 20" in text
    chunks = chunk_text(text, size=800, overlap=100)
    assert chunks[0].startswith("Leave Policy\nSick leave")


def test_reads_text_in_other_encodings(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_bytes("Café prices rose.".encode("latin-1"))
    assert read_document(path) == "Café prices rose."


def test_unsupported_type_raises(tmp_path):
    path = tmp_path / "virus.exe"
    path.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        read_document(path)


def test_load_documents_skips_broken_and_hidden_files(tmp_path):
    (tmp_path / "good.md").write_text("fine")
    (tmp_path / "broken.pdf").write_bytes(b"not really a pdf")
    (tmp_path / ".seeded").write_text("")
    make_pdf(tmp_path / "real.pdf", "Hello from a PDF")
    docs = load_documents(tmp_path)
    assert sorted(docs) == ["good.md", "real.pdf"]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("report.PDF", "report.pdf"),
        ("../../etc/passwd.md", "passwd.md"),
        ("my file (final).docx", "my file _final.docx"),
        ("", "document"),
        ("...md", "document.md"),
    ],
)
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected
