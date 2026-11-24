"""Install the Reference Image Mapper plugin into Neon Player's plugin folder.

Usage (any Python >= 3.8, standard library only):

    python tools/install_plugin.py                 # -> ~/Pupil Labs/Neon Player/plugins
    python tools/install_plugin.py --target DIR    # another plugin folder
    python tools/install_plugin.py --zip FILE.zip  # build a zip to unpack into the plugin folder

The plugin folder ``reference_image_mapper`` receives a copy of the ``neon_rim``
engine, so nothing has to be pip-installed into Neon Player, and of ``docs/*.md``
(linked from the plugin's Help window).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = ROOT / "neon_player_plugin" / "reference_image_mapper"
ENGINE_SRC = ROOT / "src" / "neon_rim"
NAME = "reference_image_mapper"


def build(dest_parent: Path) -> Path:
    dest = dest_parent / NAME
    if dest.exists():
        shutil.rmtree(dest)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(PLUGIN_SRC, dest, ignore=ignore)
    shutil.copytree(ENGINE_SRC, dest / "neon_rim", ignore=ignore)
    (dest / "docs").mkdir()
    for doc in (ROOT / "docs").glob("*.md"):  # linked from the plugin's Help window
        shutil.copy2(doc, dest / "docs")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=Path, default=Path.home() / "Pupil Labs" / "Neon Player" / "plugins")
    ap.add_argument("--zip", type=Path, help="write a zip archive instead of installing")
    args = ap.parse_args()
    if args.zip:
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp))
            out = shutil.make_archive(str(args.zip.with_suffix("")), "zip", tmp, NAME)
        print(f"written {out}; unpack it into your Neon Player plugin folder")
        return 0
    args.target.mkdir(parents=True, exist_ok=True)
    dest = build(args.target)
    print(f"installed {dest}\nRestart Neon Player and enable 'Reference Image Mapper (planar)' under Plugins.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
