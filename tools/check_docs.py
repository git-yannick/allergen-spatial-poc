"""Check repository-local Markdown file links without network access."""
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def broken_links(root=ROOT):
    errors = []
    documents = sorted(root.glob('*.md')) + sorted((root/'docs').rglob('*.md')) + sorted((root/'benchmarks').rglob('*.md')) + [root/'data/README.md']
    for document in documents:
        text = re.sub(r'```.*?```', '', document.read_text(), flags=re.S)
        for match in re.finditer(r'!?\[[^\]]*\]\(([^\s)]+)(?:\s+"[^"]*")?\)', text):
            target = unquote(match[1].split('#', 1)[0])
            if not target or re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', target):
                continue
            resolved = (document.parent/target).resolve()
            try:
                relative = resolved.relative_to(root.resolve())
            except ValueError:
                errors.append(f'{document.relative_to(root)}: link leaves repository: {target}')
                continue
            # Historical evidence is deliberately ignored/local, not a broken source link.
            if relative.parts[0] in {'results', 'outputs', '.cache'}:
                continue
            if not resolved.exists():
                errors.append(f'{document.relative_to(root)}: missing {target}')
    return errors


def main():
    errors = broken_links()
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print('Repository-local Markdown file links passed (no network requests).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
