import json
import re
import sys
import unittest
from collections import Counter
from dataclasses import dataclass, field, asdict
from urllib.parse import urlparse, parse_qs

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
NOISE_RE = re.compile(r"\[[^\]]*\]")
FILLER_RE = re.compile(r"\b(um+|uh+|erm|you know)\b[,]?\s*", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "we",
    "which", "will", "with", "also", "such", "so", "than", "then", "there", "these", "they",
    "today", "our", "us", "you", "your", "how", "what", "when", "who", "if", "too", "all",
}

SAMPLE_VIDEO_URL = "https://www.youtube.com/watch?v=aBcDeFgHiJk"

SAMPLE_TRANSCRIPT = [
    (0, "[Music]"),
    (5, "Hello everyone and welcome to this lecture on photosynthesis."),
    (45, "Um, today we will look at how plants turn light into chemical energy."),
    (120, "Photosynthesis takes place inside the chloroplasts of plant cells."),
    (122, "Photosynthesis takes place inside the chloroplasts of plant cells."),
    (200, "Chloroplasts contain chlorophyll, the green pigment that absorbs sunlight."),
    (300, "The process has two stages, the light reactions and the Calvin cycle."),
    (420, "In the light reactions, chlorophyll absorbs light and splits water into oxygen, protons and electrons."),
    (540, "The oxygen is released as a waste product, which is the oxygen we breathe."),
    (660, "The light reactions also produce ATP and NADPH, which store energy for the next stage."),
    (780, "The Calvin cycle takes place in the stroma of the chloroplast."),
    (900, "In the Calvin cycle, carbon dioxide is fixed into sugar using the enzyme Rubisco."),
    (1020, "The ATP and NADPH from the light reactions power every step of the Calvin cycle."),
    (1140, "Uh, the overall result is glucose, which the plant uses for growth and energy."),
    (1260, "Several factors limit the rate of photosynthesis, including light intensity, carbon dioxide concentration and temperature."),
    (1380, "If the temperature is too high, enzymes such as Rubisco stop working properly."),
    (1500, "Farmers use this knowledge in greenhouses by controlling light, carbon dioxide and temperature."),
    (1620, "[Applause]"),
    (1700, "To summarise, photosynthesis converts light, water and carbon dioxide into glucose and oxygen."),
    (2000, "Thank you for listening."),
]


@dataclass
class Segment:
    start: float
    text: str


@dataclass
class Chunk:
    index: int
    segments: list[Segment]

    @property
    def start(self) -> float:
        return self.segments[0].start

    @property
    def end(self) -> float:
        return self.segments[-1].start

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)


@dataclass
class KeyPoint:
    text: str
    start: float
    support: float
    chunk_index: int = -1
    link: str = ""


@dataclass
class Summary:
    video_id: str
    mode: str
    abstract: str
    key_points: list[KeyPoint] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def parse_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    candidate = ""
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/")
    elif host in ("youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) == 2 and parts[0] in ("embed", "shorts", "live"):
                candidate = parts[1]
    if not VIDEO_ID_RE.match(candidate):
        raise ValueError(f"Not a valid YouTube video link: {url}")
    return candidate


def format_time(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def timestamp_link(video_id: str, seconds: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


def clean_segments(raw: list[tuple[float, str]]) -> list[Segment]:
    cleaned: list[Segment] = []
    for start, text in raw:
        text = NOISE_RE.sub(" ", text)
        text = FILLER_RE.sub("", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        text = text[0].upper() + text[1:]
        if cleaned and cleaned[-1].text.lower() == text.lower():
            continue
        cleaned.append(Segment(float(start), text))
    return cleaned


def chunk_segments(segments: list[Segment], max_words: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Segment] = []
    words = 0
    for seg in segments:
        seg_words = len(seg.text.split())
        if current and words + seg_words > max_words:
            chunks.append(Chunk(len(chunks), current))
            current, words = [], 0
        current.append(seg)
        words += seg_words
    if current:
        chunks.append(Chunk(len(chunks), current))
    return chunks


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_RE.split(text.strip()) if s]


class LLMClient:
    def summarise(self, text: str, n_sentences: int) -> list[str]:
        raise NotImplementedError


class OfflineExtractiveSummariser(LLMClient):
    def summarise(self, text: str, n_sentences: int) -> list[str]:
        sentences = split_sentences(text)
        if len(sentences) <= n_sentences:
            return sentences
        freq = Counter(content_words(text))

        def score(sentence: str) -> float:
            words = content_words(sentence)
            return sum(freq[w] for w in set(words)) / (len(words) ** 0.5 or 1)

        ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
        return [sentences[i] for i in sorted(ranked[:n_sentences])]


def ground_timestamp(point: str, segments: list[Segment]) -> tuple[float, float]:
    wanted = set(content_words(point))
    if not wanted or not segments:
        return 0.0, 0.0
    best_start, best_overlap = segments[0].start, 0.0
    for seg in segments:
        overlap = len(wanted & set(content_words(seg.text))) / len(wanted)
        if overlap > best_overlap:
            best_start, best_overlap = seg.start, overlap
    return best_start, best_overlap


def is_supported(point: str, segments: list[Segment], threshold: float = 0.6) -> bool:
    return ground_timestamp(point, segments)[1] >= threshold


def build_key_point(text: str, segments: list[Segment], video_id: str, chunk_index: int = -1) -> KeyPoint:
    start, support = ground_timestamp(text, segments)
    return KeyPoint(text, start, round(support, 2), chunk_index, timestamp_link(video_id, start))


def summarise_single_pass(video_id: str, segments: list[Segment], llm: LLMClient,
                          n_points: int = 5) -> Summary:
    full_text = " ".join(s.text for s in segments)
    abstract = " ".join(llm.summarise(full_text, 2))
    points = [build_key_point(t, segments, video_id) for t in llm.summarise(full_text, n_points)]
    return Summary(video_id, "single_pass", abstract, points)


def summarise_hierarchical(video_id: str, segments: list[Segment], llm: LLMClient,
                           max_words: int = 60) -> Summary:
    points: list[KeyPoint] = []
    for chunk in chunk_segments(segments, max_words):
        for sentence in llm.summarise(chunk.text, 1):
            points.append(build_key_point(sentence, chunk.segments, video_id, chunk.index))
    combined = " ".join(p.text for p in points)
    abstract = " ".join(llm.summarise(combined, 2))
    return Summary(video_id, "hierarchical", abstract, points)


def summarise_video(url: str, raw_transcript: list[tuple[float, str]], llm: LLMClient,
                    mode: str = "hierarchical") -> Summary:
    video_id = parse_video_id(url)
    segments = clean_segments(raw_transcript)
    if mode == "single_pass":
        return summarise_single_pass(video_id, segments, llm)
    return summarise_hierarchical(video_id, segments, llm)


class TestInput(unittest.TestCase):
    def test_video_id_parsing(self):
        for url in ("https://www.youtube.com/watch?v=aBcDeFgHiJk&t=30s",
                    "https://youtu.be/aBcDeFgHiJk",
                    "https://www.youtube.com/embed/aBcDeFgHiJk",
                    "https://m.youtube.com/shorts/aBcDeFgHiJk"):
            self.assertEqual(parse_video_id(url), "aBcDeFgHiJk")

    def test_invalid_links_rejected(self):
        for url in ("https://example.com/watch?v=aBcDeFgHiJk", "https://youtu.be/short", "not a url"):
            with self.assertRaises(ValueError):
                parse_video_id(url)

    def test_timestamp_link_and_time_format(self):
        self.assertEqual(timestamp_link("aBcDeFgHiJk", 125.9), "https://www.youtube.com/watch?v=aBcDeFgHiJk&t=125s")
        self.assertEqual(format_time(3725), "1:02:05")
        self.assertEqual(format_time(125), "2:05")


class TestTranscript(unittest.TestCase):
    def test_cleaning_removes_noise_fillers_and_duplicates(self):
        segments = clean_segments(SAMPLE_TRANSCRIPT)
        texts = [s.text for s in segments]
        self.assertFalse(any("[" in t for t in texts))
        self.assertFalse(any(t.lower().startswith(("um", "uh")) for t in texts))
        self.assertEqual(sum("chloroplasts of plant cells" in t for t in texts), 1)

    def test_chunking_keeps_every_segment_in_time_order(self):
        segments = clean_segments(SAMPLE_TRANSCRIPT)
        chunks = chunk_segments(segments, 60)
        rejoined = [s for c in chunks for s in c.segments]
        self.assertEqual(rejoined, segments)
        starts = [c.start for c in chunks]
        self.assertEqual(starts, sorted(starts))
        self.assertGreater(len(chunks), 3)


class TestSummaries(unittest.TestCase):
    def setUp(self):
        self.llm = OfflineExtractiveSummariser()
        self.segments = clean_segments(SAMPLE_TRANSCRIPT)

    def test_hierarchical_points_are_grounded_and_spread_over_video(self):
        summary = summarise_video(SAMPLE_VIDEO_URL, SAMPLE_TRANSCRIPT, self.llm)
        segment_starts = {s.start for s in self.segments}
        self.assertTrue(all(p.start in segment_starts for p in summary.key_points))
        self.assertTrue(all(p.support >= 0.9 for p in summary.key_points))
        self.assertGreater(max(p.start for p in summary.key_points) - min(p.start for p in summary.key_points), 1000)

    def test_verification_flags_unsupported_statement(self):
        self.assertTrue(is_supported("Photosynthesis takes place inside the chloroplasts.", self.segments))
        self.assertFalse(is_supported("Plants absorb nitrogen gas from the soil at night.", self.segments))


def demo() -> None:
    llm = OfflineExtractiveSummariser()
    segments = clean_segments(SAMPLE_TRANSCRIPT)
    print(f"Video id: {parse_video_id(SAMPLE_VIDEO_URL)}")
    print(f"Cleaned {len(SAMPLE_TRANSCRIPT)} raw lines into {len(segments)} segments")
    print(f"Chunked into {len(chunk_segments(segments))} chunks of about 60 words\n")
    for mode in ("single_pass", "hierarchical"):
        summary = summarise_video(SAMPLE_VIDEO_URL, SAMPLE_TRANSCRIPT, llm, mode)
        print(f"[{mode}]\nAbstract: {summary.abstract}")
        for p in summary.key_points:
            print(f"  {format_time(p.start):>5}  {p.text}  (support {p.support})")
        print()
    print(summary.key_points[0].link)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        unittest.main(argv=["x"], verbosity=2)
    else:
        demo()
