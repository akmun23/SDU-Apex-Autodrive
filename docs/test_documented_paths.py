"""Every repository path or link named in the maintained Markdown must exist."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_documented_repository_paths_exist():
    files = subprocess.check_output(['git', 'ls-files', '-z', '*.md'], cwd=ROOT, text=True)
    missing = []
    code = r'`((?:simulation|apex_studio|docs|f1tenth_[a-z]+|sdu_apex_[a-z]+|raceline_optimizer|reference|docker|config)/[A-Za-z0-9_./-]+)`'
    for name in filter(None, files.split('\0')):
        doc = ROOT / name
        if name.startswith('reference/') or not doc.is_file():
            continue
        text = doc.read_text()
        targets = {doc.parent / ref.split('#')[0] for ref in re.findall(r'\]\(([^)\s]+)\)', text)
                   if not (re.match(r'[a-z]+:', ref) or ref.startswith('#'))}
        targets.update(ROOT / ref for ref in re.findall(code, text)
                       if '.venv' not in ref and not re.fullmatch(r'sdu_apex_msgs/[A-Z]\w+', ref))
        missing.extend((name, str(path.relative_to(ROOT))) for path in targets if not path.exists())
    assert not missing, sorted(missing)
