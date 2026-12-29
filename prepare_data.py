"""Prepare TADCluster corpora from public Stack Exchange and News2013 datasets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
import random
import re
from typing import Dict, Iterator, List, Mapping, Sequence
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import pandas as pd

from analysis import SO_PROBE_PAIRS, so_probe_question_ids

SEED = 42
TARGET_TAGS = ("java", "python", "javascript", "machine-learning")
D3_YEAR_COUNTS = {2017: 3333, 2018: 3333, 2019: 3333, 2020: 3333, 2021: 3332, 2022: 3332}
SO_PROBE_TAGS = ("python", "numpy", "pandas")


@dataclass
class Reservoir:
    """Uniform single-pass reservoir sampler."""

    limit: int
    rng: random.Random
    seen: int = 0
    rows: List[dict] | None = None

    def __post_init__(self) -> None:
        self.rows = []

    def add(self, row: dict) -> None:
        self.seen += 1
        assert self.rows is not None
        if len(self.rows) < self.limit:
            self.rows.append(row)
            return
        j = self.rng.randrange(self.seen)
        if j < self.limit:
            self.rows[j] = row


def _parse_iso_datetime(value: str) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _strip_html_and_block_code(title: str, body: str) -> str:
    """Remove HTML markup and standalone <pre> code blocks while keeping inline identifiers."""
    title = html.unescape(title or "")
    body = html.unescape(body or "")
    soup = BeautifulSoup(body, "html.parser")
    for node in soup.find_all("pre"):
        node.decompose()
    for node in soup.find_all("code"):
        node.unwrap()
    body_text = soup.get_text(" ", strip=True)
    combined = f"{title} {body_text}".lower()
    return re.sub(r"\s+", " ", combined).strip()


def _truncate_tokens(text: str, max_tokens: int) -> str:
    tokens = text.split()
    return " ".join(tokens[:max_tokens]) if len(tokens) > max_tokens else text


def _parse_tags(raw: str) -> List[str]:
    if not raw:
        return []
    # Support both legacy XML <tag> format and pipe-delimited tags.
    if "<" in raw:
        return re.findall(r"<([^<>]+)>", raw.lower())
    return [tok.strip().lower() for tok in raw.split("|") if tok.strip()]


def _iter_xml_rows(path: Path) -> Iterator[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "row":
            yield dict(elem.attrib)
        elem.clear()


def _question_row(attrs: Mapping[str, str], source: str) -> dict | None:
    if attrs.get("PostTypeId") != "1":
        return None
    created = _parse_iso_datetime(attrs.get("CreationDate", ""))
    if created is None:
        return None
    text = _strip_html_and_block_code(attrs.get("Title", ""), attrs.get("Body", ""))
    if not text:
        return None
    return {
        "id": str(attrs.get("Id", "")),
        "text": text,
        "timestamp": created.isoformat(),
        "source": source,
        "score": int(attrs.get("Score", "0") or 0),
        "tags": "|".join(_parse_tags(attrs.get("Tags", ""))),
    }


def _primary_target_tag(tags: Sequence[str]) -> str | None:
    present = set(tags)
    for tag in TARGET_TAGS:
        if tag in present:
            return tag
    return None


def _balanced_counts(total: int, strata: Sequence[str]) -> Dict[str, int]:
    base, remainder = divmod(total, len(strata))
    return {name: base + (1 if i < remainder else 0) for i, name in enumerate(strata)}


def build_d1(stackoverflow_dir: Path, output: Path, seed: int = SEED) -> None:
    """Build D1 (1,698 Stack Overflow questions, 2021-2022, score >= 5, comments >= 3)."""
    posts = stackoverflow_dir / "Posts.xml"
    comments = stackoverflow_dir / "Comments.xml"
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    stop = datetime(2023, 1, 1, tzinfo=timezone.utc)

    candidates: Dict[str, dict] = {}
    for attrs in _iter_xml_rows(posts):
        row = _question_row(attrs, "StackOverflow")
        if row is None or row["score"] < 5:
            continue
        dt = _parse_iso_datetime(row["timestamp"])
        if dt is None or not (start <= dt < stop):
            continue
        tags = row["tags"].split("|") if row["tags"] else []
        stratum = _primary_target_tag(tags)
        if stratum is None:
            continue
        row["stratum"] = stratum
        candidates[row["id"]] = row

    if not candidates:
        raise RuntimeError("No D1 candidates found. Check the Stack Overflow dump directory.")

    comment_counts: Counter[str] = Counter()
    candidate_ids = set(candidates)
    for attrs in _iter_xml_rows(comments):
        post_id = attrs.get("PostId")
        if post_id in candidate_ids:
            comment_counts[post_id] += 1

    eligible_by_tag: Dict[str, List[dict]] = defaultdict(list)
    for post_id, row in candidates.items():
        if comment_counts[post_id] >= 3:
            item = dict(row)
            item["comment_count"] = int(comment_counts[post_id])
            eligible_by_tag[item["stratum"]].append(item)

    targets = _balanced_counts(1698, TARGET_TAGS)
    rng = random.Random(seed)
    selected: List[dict] = []
    for tag in TARGET_TAGS:
        pool = sorted(eligible_by_tag[tag], key=lambda x: int(x["id"]))
        if len(pool) < targets[tag]:
            raise RuntimeError(f"D1 stratum '{tag}' has {len(pool)} eligible rows, fewer than {targets[tag]}.")
        selected.extend(rng.sample(pool, targets[tag]))

    _write_study_csv(selected, output)


def _reservoir_questions(
    posts_xml: Path,
    source: str,
    start: datetime,
    stop: datetime,
    limit: int,
    seed: int,
) -> List[dict]:
    reservoir = Reservoir(limit=limit, rng=random.Random(seed))
    for attrs in _iter_xml_rows(posts_xml):
        row = _question_row(attrs, source)
        if row is None:
            continue
        dt = _parse_iso_datetime(row["timestamp"])
        if dt is not None and start <= dt < stop:
            reservoir.add(row)
    assert reservoir.rows is not None
    if len(reservoir.rows) != limit:
        raise RuntimeError(f"{source}: found {len(reservoir.rows)} rows; {limit} required.")
    return reservoir.rows


def build_d2(
    superuser_dir: Path,
    serverfault_dir: Path,
    askubuntu_dir: Path,
    output: Path,
    seed: int = SEED,
    start: datetime | None = None,
    stop: datetime | None = None,
) -> None:
    """Build D2 (300 questions each from Super User, Server Fault, and Ask Ubuntu)."""
    if start is None or stop is None or start >= stop:
        raise ValueError("D2 requires valid start < stop UTC timestamps.")
    specs = [
        (superuser_dir, "SuperUser", 300, seed + 11),
        (serverfault_dir, "ServerFault", 300, seed + 23),
        (askubuntu_dir, "AskUbuntu", 300, seed + 37),
    ]
    selected: List[dict] = []
    for folder, source, count, local_seed in specs:
        selected.extend(_reservoir_questions(folder / "Posts.xml", source, start, stop, count, local_seed))
    _write_study_csv(selected, output)


def build_d3(stackoverflow_dir: Path, output: Path, seed: int = SEED) -> None:
    """Build D3 (19,996 year-stratified Stack Overflow questions, 2017-2022)."""
    reservoirs = {
        year: Reservoir(limit=count, rng=random.Random(seed + year))
        for year, count in D3_YEAR_COUNTS.items()
    }
    for attrs in _iter_xml_rows(stackoverflow_dir / "Posts.xml"):
        row = _question_row(attrs, "StackOverflow")
        if row is None:
            continue
        dt = _parse_iso_datetime(row["timestamp"])
        if dt is None or dt.year not in reservoirs:
            continue
        reservoirs[dt.year].add(row)

    selected: List[dict] = []
    for year in sorted(reservoirs):
        res = reservoirs[year]
        assert res.rows is not None
        if len(res.rows) != res.limit:
            raise RuntimeError(f"D3 year {year}: expected {res.limit} rows, found {len(res.rows)}.")
        selected.extend(res.rows)
    _write_study_csv(selected, output)


def build_so_probe_background(
    stackoverflow_dir: Path,
    output: Path,
    half_window_days: float = 43.0,
    tags: Sequence[str] = SO_PROBE_TAGS,
) -> None:
    """Extract target SO-Probe posts and contemporaneous tagged background posts from Posts.xml."""
    target_ids = {str(qid) for qid in so_probe_question_ids()}
    target_dates = {
        datetime.fromisoformat(p.earlier_date).replace(tzinfo=timezone.utc) for p in SO_PROBE_PAIRS
    } | {
        datetime.fromisoformat(p.later_date).replace(tzinfo=timezone.utc) for p in SO_PROBE_PAIRS
    }
    half_delta = timedelta(days=half_window_days)
    allowed_tags = {t.lower() for t in tags}

    target_rows: Dict[str, dict] = {}
    background_rows: Dict[str, dict] = {}
    for attrs in _iter_xml_rows(stackoverflow_dir / "Posts.xml"):
        if attrs.get("PostTypeId") != "1":
            continue
        pid = str(attrs.get("Id", ""))
        row = _question_row(attrs, "StackOverflow")
        if row is None:
            continue
        if pid in target_ids:
            item = dict(row)
            item["role"] = "target"
            target_rows[pid] = item
            continue
        post_tags = set(row["tags"].split("|")) if row["tags"] else set()
        if not (post_tags & allowed_tags):
            continue
        dt = _parse_iso_datetime(row["timestamp"])
        if dt is None:
            continue
        if any(abs(dt - td) <= half_delta for td in target_dates):
            item = dict(row)
            item["role"] = "background"
            background_rows[pid] = item

    rows = list(target_rows.values()) + list(background_rows.values())
    _write_study_csv(rows, output)


def _write_study_csv(rows: Sequence[Mapping], output: Path) -> None:
    if not rows:
        raise ValueError("No rows available to write.")
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    required = ["id", "text", "timestamp", "source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.drop_duplicates(subset=["id", "source"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    df = df.sort_values(["timestamp", "source", "id"]).reset_index(drop=True)
    df.to_csv(output, index=False)
    span = (df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86_400.0
    print(f"wrote {len(df)} rows -> {output} (span: {span:.1f} days)")


def _load_json_array(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        obj = json.load(fh)
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in ("documents", "articles", "data", "items"):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if isinstance(x, dict)]
    raise ValueError(f"Unsupported JSON structure in {path}")


def _get_first(item: Mapping, names: Sequence[str]):
    for name in names:
        if name in item and item[name] not in (None, ""):
            return item[name]
    return None


def _pick_news_label_field(items: Sequence[Mapping], expected_events: int | None) -> str:
    candidates = ("event_id", "eventUri", "event_uri", "cluster", "story_id", "event")
    scored = []
    for field in candidates:
        values = [str(x[field]) for x in items if x.get(field) not in (None, "")]
        if not values:
            continue
        unique = len(set(values))
        error = abs(unique - expected_events) if expected_events else 0
        scored.append((error, -len(values), field, unique))
    if not scored:
        raise ValueError("Could not locate an event-label field in the News2013 JSON.")
    scored.sort()
    _, _, field, unique = scored[0]
    if expected_events is not None and unique != expected_events:
        raise ValueError(f"Label field '{field}' has {unique} events, expected {expected_events}.")
    return field


def build_news2013_split(
    input_json: Path,
    output: Path,
    expected_docs: int,
    expected_events: int,
    max_tokens: int = 256,
) -> None:
    """Convert a News2013 English JSON split into CSV with optional token truncation."""
    raw = _load_json_array(input_json)
    english = [
        item
        for item in raw
        if str(_get_first(item, ("lang", "language")) or "").strip().lower() in {"eng", "en", "english"}
    ]
    if len(english) != expected_docs:
        raise ValueError(f"English split contains {len(english)} documents; expected {expected_docs}.")
    label_field = _pick_news_label_field(english, expected_events)

    rows = []
    for item in english:
        body = _get_first(item, ("text", "body", "content", "article")) or ""
        title = _get_first(item, ("title", "headline")) or ""
        date = _get_first(item, ("date", "timestamp", "published", "published_at"))
        time_value = _get_first(item, ("time",))
        if time_value is not None and date is not None:
            date_text = str(date).strip()
            if not re.search(r"[T\s]\d{1,2}:\d{2}", date_text):
                date = f"{date_text} {time_value}"
        dt = pd.to_datetime(date, utc=True, errors="coerce")
        if pd.isna(dt):
            raise ValueError(f"Invalid News2013 timestamp for document {item.get('id')}.")
        text = _strip_html_and_block_code(str(title), str(body))
        if max_tokens > 0:
            text = _truncate_tokens(text, max_tokens)
        source_value = _get_first(item, ("source", "publisher"))
        if isinstance(source_value, Mapping):
            source_value = _get_first(source_value, ("title", "name", "id"))
        rows.append(
            {
                "id": str(_get_first(item, ("id", "article_id", "doc_id"))),
                "text": text,
                "timestamp": dt.isoformat(),
                "source": str(source_value or "News2013"),
                "event_label": str(item[label_field]),
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df["id"].duplicated().any():
        raise ValueError("Duplicate News2013 document IDs detected.")
    if df["event_label"].nunique() != expected_events:
        raise ValueError("Unexpected News2013 event count after conversion.")
    df = df.sort_values(["timestamp", "id"]).reset_index(drop=True)
    df.to_csv(output, index=False)
    print(f"wrote {len(df)} rows / {df['event_label'].nunique()} events -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("d1", help="Build D1 from a Stack Overflow XML dump")
    p1.add_argument("--stackoverflow", type=Path, required=True)
    p1.add_argument("--output", type=Path, default=Path("data/D1.csv"))

    p2 = sub.add_parser("d2", help="Build D2 from Super User, Server Fault, and Ask Ubuntu dumps")
    p2.add_argument("--superuser", type=Path, required=True)
    p2.add_argument("--serverfault", type=Path, required=True)
    p2.add_argument("--askubuntu", type=Path, required=True)
    p2.add_argument("--start", required=True, help="Inclusive UTC start timestamp (ISO-8601)")
    p2.add_argument("--stop", required=True, help="Exclusive UTC stop timestamp (ISO-8601)")
    p2.add_argument("--output", type=Path, default=Path("data/D2.csv"))

    p3 = sub.add_parser("d3", help="Build D3 from a Stack Overflow XML dump")
    p3.add_argument("--stackoverflow", type=Path, required=True)
    p3.add_argument("--output", type=Path, default=Path("data/D3.csv"))

    ps = sub.add_parser("so-probe", help="Extract SO-Probe target and contemporaneous background posts")
    ps.add_argument("--stackoverflow", type=Path, required=True)
    ps.add_argument("--half-window-days", type=float, default=43.0)
    ps.add_argument("--output", type=Path, default=Path("data/so_probe_posts.csv"))

    pn = sub.add_parser("news2013", help="Convert News2013 English JSON splits")
    pn.add_argument("--dev", type=Path, required=True)
    pn.add_argument("--test", type=Path, required=True)
    pn.add_argument("--max-tokens", type=int, default=256)
    pn.add_argument("--output-dir", type=Path, default=Path("data"))

    args = parser.parse_args()
    if args.command == "d1":
        build_d1(args.stackoverflow, args.output)
    elif args.command == "d2":
        start = _parse_iso_datetime(args.start)
        stop = _parse_iso_datetime(args.stop)
        if start is None or stop is None:
            raise ValueError("D2 --start and --stop must be valid ISO-8601 timestamps.")
        build_d2(args.superuser, args.serverfault, args.askubuntu, args.output, start=start, stop=stop)
    elif args.command == "d3":
        build_d3(args.stackoverflow, args.output)
    elif args.command == "so-probe":
        build_so_probe_background(args.stackoverflow, args.output, half_window_days=args.half_window_days)
    elif args.command == "news2013":
        build_news2013_split(args.dev, args.output_dir / "news2013_train.csv", 12_233, 593, args.max_tokens)
        build_news2013_split(args.test, args.output_dir / "news2013_test.csv", 8_726, 222, args.max_tokens)


if __name__ == "__main__":
    main()
