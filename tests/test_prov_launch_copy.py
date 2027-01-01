"""Checks on the three English launch-copy drafts (format limits + honesty rules)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

COPY_DIR = Path(__file__).resolve().parent / "fixtures" / "providers_launch_copy"
PCT_RE = re.compile(r"\d+(?:\.\d+)?\s?%")
ACCOUNT_URL = "https://github.com/neurocu-dev"
REPO_TBD = "Repo link: TBD (insert after publishing)"


def _read(name: str) -> str:
    return (COPY_DIR / name).read_text(encoding="utf-8")


def _hn_parts(text: str) -> tuple[str, str]:
    title = ""
    body = ""
    lines = text.splitlines()
    mode = None
    for line in lines:
        stripped = line.strip()
        if stripped.lower() == "## title":
            mode = "title"
            continue
        if stripped.lower() == "## body":
            mode = "body"
            continue
        if stripped.startswith("## "):
            mode = None
            continue
        if mode == "title" and stripped and not title:
            title = stripped
        elif mode == "body":
            body += line + "\n"
    return title, body.strip()


def _tweets(text: str) -> list[str]:
    parts = re.split(r"^## Tweet \d/6\s*$", text, flags=re.M)
    return [p.strip() for p in parts[1:]]


class TestFilesExist(unittest.TestCase):
    def test_three_copy_files_exist(self):
        for name in ("hacker_news_post.md", "reddit_localllama_post.md", "x_thread_EN.md"):
            self.assertTrue((COPY_DIR / name).is_file(), msg=name)


class TestHackerNews(unittest.TestCase):
    def setUp(self):
        self.text = _read("hacker_news_post.md")
        self.title, self.body = _hn_parts(self.text)

    def test_title_within_80_chars(self):
        self.assertTrue(self.title.startswith("Show HN:"))
        self.assertLessEqual(len(self.title), 80, msg=f"{len(self.title)} chars: {self.title}")

    def test_body_within_300_words(self):
        words = self.body.split()
        self.assertLessEqual(len(words), 300, msg=f"{len(words)} words")
        self.assertGreaterEqual(len(words), 150)

    def test_honesty_markers(self):
        self.assertIn(REPO_TBD, self.text)
        self.assertIn(ACCOUNT_URL, self.text)
        self.assertIn("not posting benchmark numbers", self.body.lower())

    def test_no_percentages(self):
        self.assertIsNone(PCT_RE.search(self.text))


class TestReddit(unittest.TestCase):
    def setUp(self):
        self.text = _read("reddit_localllama_post.md")

    def test_long_form_length(self):
        self.assertGreaterEqual(len(self.text.split()), 400)

    def test_required_arguments_present(self):
        low = self.text.lower()
        for needle in ("UI Automation", "Dual-brain", "Qwen3-VL", "Foveal", "Saccadic", "circuit breaker", "TargetRef", "L1", "L5"):
            self.assertIn(needle.lower(), low, msg=needle)

    def test_honesty_and_links(self):
        self.assertIn(REPO_TBD, self.text)
        self.assertIn(ACCOUNT_URL, self.text)
        self.assertIn("no benchmark numbers", self.text.lower())

    def test_no_percentages_or_invented_repo_link(self):
        self.assertIsNone(PCT_RE.search(self.text))
        self.assertNotIn("github.com/neurocu-dev/NeuroCU", self.text)
        self.assertNotIn("github.com/neurocu-dev/neurocu", self.text)


class TestXThread(unittest.TestCase):
    def setUp(self):
        self.text = _read("x_thread_EN.md")
        self.tweets = _tweets(self.text)

    def test_six_tweets(self):
        self.assertEqual(len(self.tweets), 6, msg=[len(t) for t in self.tweets])

    def test_each_tweet_within_270_chars(self):
        for i, tweet in enumerate(self.tweets, 1):
            self.assertLessEqual(len(tweet), 270, msg=f"tweet {i}: {len(tweet)} chars")
            self.assertGreaterEqual(len(tweet), 100, msg=f"tweet {i} too short")

    def test_links_only_in_last_tweet(self):
        self.assertIn(REPO_TBD, self.tweets[-1])
        self.assertIn(ACCOUNT_URL, self.tweets[-1])
        for t in self.tweets[:-1]:
            self.assertNotIn("http", t)

    def test_no_percentages(self):
        self.assertIsNone(PCT_RE.search(self.text))


if __name__ == "__main__":
    unittest.main()
