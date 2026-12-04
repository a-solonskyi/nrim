"""Install the NRIM 2D plugin into Neon Player's plugin folder.

Usage (any Python >= 3.8, standard library only):

    python tools/install_plugin.py                 # -> ~/Pupil Labs/Neon Player/plugins
    python tools/install_plugin.py --target DIR    # another plugin folder
    python tools/install_plugin.py --zip FILE.zip  # build a zip to unpack into the plugin folder

The plugin folder ``nrim_plugin`` receives a copy of the ``nrim``
engine, so nothing has to be pip-installed into Neon Player, and of ``docs/*.md``
(linked from the plugin's Help window).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = ROOT / "neon_player_plugin" / "nrim_plugin"
ENGINE_SRC = ROOT / "src" / "nrim"
NAME = "nrim_plugin"
LEGACY_NAME = "reference_image_mapper"  # v0.9.0; same plugin class, so it must not stay next to the new one


def build(dest_parent: Path) -> Path:
    dest = dest_parent / NAME
    if dest.exists():
        shutil.rmtree(dest)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(PLUGIN_SRC, dest, ignore=ignore)
    shutil.copytree(ENGINE_SRC, dest / "nrim", ignore=ignore)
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
    legacy = args.target / LEGACY_NAME
    if (legacy / "__init__.py").exists():
        shutil.rmtree(legacy)
        print(f"removed the old version {legacy}")
    print(f"installed {dest}\nRestart Neon Player and enable 'NRIM 2D' under Plugins.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
