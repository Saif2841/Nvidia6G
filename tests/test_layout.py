"""Check repository navigation with case-sensitive paths, including on Windows."""
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestLayout(unittest.TestCase):
    def test_phase_guides_and_replays(self):
        for number in range(1, 10):
            phase = ROOT / "phases" / f"phase{number:02d}"
            self.assertTrue((phase / "README.md").is_file())
            if number >= 3:
                replay = "junction_live" if number == 3 else f"phase{number}"
                for extension in ("html", "mp4", "png"):
                    self.assertTrue((phase / "demo" / f"{replay}.{extension}").is_file())

    def test_documentation_links(self):
        guides = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"),
                  *(ROOT / "phases").rglob("*.md")]
        for guide in guides:
            content = guide.read_text(encoding="utf-8")
            links = re.findall(r'\]\(([^)]+)\)|(?:href|src)="([^"]+)"', content)
            for markdown, html in links:
                target = (markdown or html).split("#")[0]
                if not target or "://" in target:
                    continue
                with self.subTest(guide=guide.name, target=target):
                    folder = guide.parent
                    for part in Path(target).parts:
                        if part == "..":
                            folder = folder.parent
                        else:
                            self.assertIn(part, {path.name for path in folder.iterdir()})
                            folder = folder / part
