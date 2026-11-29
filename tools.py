"""Tools for the code Q&A agent. They only look inside ROOT, the project being asked about."""
from pathlib import Path

ROOT = Path.cwd().resolve()  # agent.py points this at the project folder the user chose
SKIP_DIRS = {"node_modules", "__pycache__"}  # never listed or read, like anything hidden (.git, .venv, .env)
MAX_FILE_BYTES = 100_000
MAX_LISTED = 200   # most paths list_files returns
MAX_MATCHES = 50   # most lines search_code returns

TOOLS = [
    {
        "name": "list_files",
        "description": "List the files in the project, or in one folder of it, as paths relative to the project root. "
                       "Hidden files and dependency folders are left out.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Folder to list, relative to the project root. Default: the whole project."}},
        },
    },
    {
        "name": "search_code",
        "description": "Search the project's text files for a word or phrase (plain text, not case-sensitive). "
                       "Returns matching lines as path:line: text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to look for, e.g. a function name"},
                "path": {"type": "string", "description": "Folder or file to search in. Default: the whole project."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a text file in the project. Each line starts with its line number. "
                       "Give start_line and end_line to read only part of a long file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project root, e.g. src/app.py"},
                "start_line": {"type": "integer", "description": "First line to read. Default: 1"},
                "end_line": {"type": "integer", "description": "Last line to read. Default: the end of the file"},
            },
            "required": ["path"],
        },
    },
]


def is_skipped(name):
    return name.startswith(".") or name in SKIP_DIRS


def resolve(path):
    """Turn a path from the model into an absolute path, refusing anything outside ROOT or skipped."""
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("the path is outside the project folder")
    if any(is_skipped(part) for part in target.relative_to(ROOT).parts):
        raise ValueError("hidden files and folders (such as .env and .git) and dependency folders cannot be read")
    return target


def project_files(folder):
    """Yield every file under folder, skipping hidden and dependency folders without walking into them."""
    for dirpath, dirnames, filenames in folder.walk():
        dirnames[:] = sorted(d for d in dirnames if not is_skipped(d))
        for name in sorted(filenames):
            file = dirpath / name
            # A link could point outside the project, so check where it really leads.
            if not is_skipped(name) and file.resolve().is_relative_to(ROOT):
                yield file


def text_of(file):
    """Return the file's text, or None if it is too large or not UTF-8 text (an image, for example)."""
    if file.stat().st_size > MAX_FILE_BYTES:
        return None
    try:
        return file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def relative(file):
    return file.relative_to(ROOT).as_posix()


# ---- tools ----

def list_files(path="."):
    folder = resolve(path)
    if not folder.is_dir():
        raise ValueError(f"there is no folder at {path}")
    files = [relative(file) for file in project_files(folder)]
    if not files:
        return "(no files)"
    listing = "\n".join(files[:MAX_LISTED])
    if len(files) > MAX_LISTED:
        listing += f"\n... and {len(files) - MAX_LISTED} more. List a subfolder to see them."
    return listing


def search_code(query, path="."):
    target = resolve(path)
    if not target.exists():
        raise ValueError(f"there is no file or folder at {path}")
    files = [target] if target.is_file() else project_files(target)
    matches = []
    for file in files:
        for number, line in enumerate((text_of(file) or "").splitlines(), start=1):
            if query.lower() in line.lower():
                matches.append(f"{relative(file)}:{number}: {line.strip()[:200]}")
                if len(matches) > MAX_MATCHES:
                    return "\n".join(matches[:MAX_MATCHES]) + f"\n... more than {MAX_MATCHES} matches. Search for something more specific."
    return "\n".join(matches) or f"no matches for {query!r}"


def read_file(path, start_line=1, end_line=None):
    file = resolve(path)
    if not file.is_file():
        raise ValueError(f"there is no file at {path}")
    text = text_of(file)
    if text is None:
        raise ValueError(f"{path} is larger than {MAX_FILE_BYTES} bytes or is not UTF-8 text")
    lines = text.splitlines()
    first = max(start_line, 1)
    last = len(lines) if end_line is None else min(end_line, len(lines))
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(first, last + 1)) or "(no lines in that range)"


TOOL_FUNCTIONS = {"list_files": list_files, "search_code": search_code, "read_file": read_file}


def run_tool(block):
    """Run one tool_use block and return the tool_result block that answers it."""
    try:
        if block.name not in TOOL_FUNCTIONS:
            raise ValueError(f"unknown tool {block.name}")
        output = TOOL_FUNCTIONS[block.name](**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": output}
    except Exception as e:  # send the error back so the model can fix its call or explain
        return {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {e}", "is_error": True}
