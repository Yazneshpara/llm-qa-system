import re
from dataclasses import asdict, dataclass

from .loaders import load_documents

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str

    def to_dict(self):
        return asdict(self)


def check_sizes(size, overlap):
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")


def split_text(text, size=800, overlap=150):
    check_sizes(size, overlap)
    text = " ".join(text.split())
    length = len(text)
    chunks = []
    start = 0
    while start < length:
        end = min(start + size, length)
        if end < length:
            space = text.rfind(" ", start, end + 1)
            if space > start:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = end - overlap
        boundary = text.find(" ", next_start, end)
        next_start = boundary + 1 if boundary != -1 else end
        start = next_start if next_start > start else end
    return chunks


def split_sections(text):
    title = None
    heading = None
    lines = []
    sections = []
    for line in text.splitlines():
        match = HEADING.match(line.strip())
        if not match:
            lines.append(line)
            continue
        if any(l.strip() for l in lines):
            sections.append((heading, "\n".join(lines)))
        lines = []
        if len(match.group(1)) == 1 and title is None:
            title = match.group(2)
            heading = None
        else:
            heading = match.group(2)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines)))
    return title, sections


def paragraphs_of(body):
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]


def overlap_tail(text, overlap):
    if overlap <= 0:
        return ""
    tail = []
    total = 0
    for sentence in reversed(SENTENCE_END.split(text)):
        if total + len(sentence) + 1 > overlap:
            break
        tail.insert(0, sentence)
        total += len(sentence) + 1
    return " ".join(tail)


def pack_paragraphs(paragraphs, budget, overlap):
    pieces = []
    current = []
    for paragraph in paragraphs:
        parts = [paragraph] if len(paragraph) <= budget else split_text(paragraph, budget, min(overlap, budget // 2))
        for part in parts:
            if current and len("\n\n".join(current + [part])) > budget:
                pieces.append("\n\n".join(current))
                tail = overlap_tail(current[-1], overlap)
                current = [tail] if tail and len(tail) + 2 + len(part) <= budget else []
            current.append(part)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_text(text, size=800, overlap=150):
    check_sizes(size, overlap)
    title, sections = split_sections(text)
    chunks = []
    for heading, body in sections:
        header = "\n".join(h for h in (title, heading) if h)
        budget = size - len(header) - 2 if header else size
        if budget < size // 2:
            header, budget = "", size
        for piece in pack_paragraphs(paragraphs_of(body), budget, min(overlap, budget - 1)):
            chunks.append(f"{header}\n\n{piece}" if header else piece)
    return chunks


def chunk_documents(docs, size=800, overlap=150):
    chunks = []
    for source, text in docs.items():
        for i, piece in enumerate(chunk_text(text, size, overlap)):
            chunks.append(Chunk(id=f"{source}#{i}", source=source, text=piece))
    return chunks
