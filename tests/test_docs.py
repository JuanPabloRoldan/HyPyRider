"""The README and the manual cover every capability, as set out in docs/manual/README.md."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
MANUAL = ROOT / "docs" / "manual"
PAGES = sorted(path for path in MANUAL.glob("*.md") if path.name != "README.md")
DOCUMENTS = [ROOT / "README.md", ROOT / "docs" / "limits.md", ROOT / "docs" / "todo.md", MANUAL / "README.md", *PAGES]


def text(path):
    return path.read_text(encoding="utf-8")


def links(path):
    return re.findall(r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"', text(path))


def anchors(path):
    """The names GitHub gives to headings."""
    headings = re.findall(r"^#+ (.+)$", text(path), re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


def test_every_module_is_in_a_table_of_the_manual():
    tables = "\n".join(line for path in [MANUAL / "README.md", *PAGES] for line in text(path).splitlines()
                       if line.startswith("|"))
    modules = {path.stem for path in (ROOT / "src" / "hypyrider").glob("*.py")} - {"__init__"}
    assert not {name for name in modules if f"`{name}`" not in tables}


def test_every_page_has_a_picture_a_tile_and_a_row():
    front, index = text(ROOT / "README.md"), text(MANUAL / "README.md")
    for page in PAGES:
        assert "../images/" in text(page), f"{page.name} has no picture"
        assert f"]({page.name})" in index, f"{page.name} is not in the table of the manual"
        assert f'href="docs/manual/{page.name}"' in front, f"{page.name} has no tile in the README"
        assert f"docs/images/tile_{page.stem.replace('-', '_')}.png" in front


def test_links_lead_somewhere():
    for path in DOCUMENTS:
        for target in (a or b for a, b in links(path)):
            if target.startswith("http"):
                continue
            name, _, anchor = target.partition("#")
            found = (path.parent / name).resolve() if name else path
            assert found.exists(), f"{path.name}: {target}"
            assert not anchor or anchor in anchors(found), f"{path.name}: {target}"


def test_every_picture_is_used():
    used = "\n".join(map(text, DOCUMENTS))
    assert not {path.name for path in (ROOT / "docs" / "images").iterdir() if path.name not in used}
