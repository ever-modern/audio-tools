"""
transliterate_filenames.py — Rename Cyrillic filenames to Latin (transliteration).
"""
import argparse
import os
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Cyrillic → Latin mapping (ISO 9 / common usage) ──────────────────
_CYRILLIC_MAP = {
    "А": "A",   "а": "a",
    "Б": "B",   "б": "b",
    "В": "V",   "в": "v",
    "Г": "G",   "г": "g",
    "Д": "D",   "д": "d",
    "Е": "E",   "е": "e",
    "Ё": "Yo",  "ё": "yo",
    "Ж": "Zh",  "ж": "zh",
    "З": "Z",   "з": "z",
    "И": "I",   "и": "i",
    "Й": "Y",   "й": "y",
    "К": "K",   "к": "k",
    "Л": "L",   "л": "l",
    "М": "M",   "м": "m",
    "Н": "N",   "н": "n",
    "О": "O",   "о": "o",
    "П": "P",   "п": "p",
    "Р": "R",   "р": "r",
    "С": "S",   "с": "s",
    "Т": "T",   "т": "t",
    "У": "U",   "у": "u",
    "Ф": "F",   "ф": "f",
    "Х": "Kh",  "х": "kh",
    "Ц": "Ts",  "ц": "ts",
    "Ч": "Ch",  "ч": "ch",
    "Ш": "Sh",  "ш": "sh",
    "Щ": "Shch","щ": "shch",
    "Ъ": "",    "ъ": "",
    "Ы": "Y",   "ы": "y",
    "Ь": "",    "ь": "",
    "Э": "E",   "э": "e",
    "Ю": "Yu",  "ю": "yu",
    "Я": "Ya",  "я": "ya",
    "І": "I",   "і": "i",
    "Ї": "Yi",  "ї": "yi",
    "Є": "Ye",  "є": "ye",
    "Ґ": "G",   "ґ": "g",
}


def has_cyrillic(text: str) -> bool:
    """Check if string contains any Cyrillic characters."""
    return bool(re.search(r"[А-Яа-яЁёІіЇїЄєҐґ]", text))


def transliterate(text: str) -> str:
    """Transliterate Cyrillic text to Latin."""
    return "".join(_CYRILLIC_MAP.get(c, c) for c in text)


def transliterate_filenames(
    directory: str,
    extensions: tuple[str, ...] | None = None,
    dry_run: bool = False,
    recursive: bool = False,
) -> list[tuple[str, str, str]]:
    """
    Rename files with Cyrillic names to transliterated Latin names.

    Args:
        directory:  path to the directory to process
        extensions: tuple of extensions to filter by (e.g. (".wav", ".mp3"))
                    None = all files
        dry_run:    if True, only print what would be renamed (no actual rename)
        recursive:  if True, recurse into subdirectories

    Returns:
        list of (old_path, new_path, status) tuples
    """
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"Directory not found: {directory}")

    results: list[tuple[str, str, str]] = []

    if recursive:
        iterable = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                iterable.append((root, f))
    else:
        iterable = [(directory, f) for f in os.listdir(directory)
                    if os.path.isfile(os.path.join(directory, f))]

    for root, filename in iterable:
        if extensions and not filename.lower().endswith(extensions):
            continue

        if not has_cyrillic(filename):
            continue

        old_path = os.path.join(root, filename)
        new_name = transliterate(filename)
        new_path = os.path.join(root, new_name)

        # Handle name collisions
        counter = 1
        base, ext = os.path.splitext(new_name)
        while os.path.exists(new_path) and old_path != new_path:
            new_name = f"{base}_{counter}{ext}"
            new_path = os.path.join(root, new_name)
            counter += 1

        if old_path == new_path:
            results.append((old_path, new_path, "unchanged"))
            continue

        if dry_run:
            print(f"  RENAME: {filename}  →  {new_name}")
            results.append((old_path, new_path, "dry-run"))
        else:
            os.rename(old_path, new_path)
            print(f"  RENAMED: {filename}  →  {new_name}")
            results.append((old_path, new_path, "renamed"))

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rename Cyrillic filenames to Latin transliteration"
    )
    parser.add_argument("directory", help="Directory containing files to rename")
    parser.add_argument(
        "-e", "--extensions", nargs="+", default=[],
        help="Only process these extensions (e.g. .wav .mp3)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", default=True,
        help="Preview changes without renaming (default: on)"
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Actually apply the renames (dry-run by default)"
    )
    parser.add_argument(
        "-r", "--recursive", action="store_true",
        help="Process subdirectories recursively"
    )
    args = parser.parse_args()

    exts = tuple(e.lower() if e.startswith(".") else f".{e.lower()}"
                 for e in args.extensions) if args.extensions else None

    results = transliterate_filenames(
        args.directory,
        extensions=exts,
        dry_run=not args.apply,
        recursive=args.recursive,
    )

    renamed = len([r for r in results if r[2] in ("renamed", "dry-run")])
    print(f"\n{'DRY RUN: ' if not args.apply else ''}{renamed} file(s) to rename")
