"""Upload Extract Agent as a Docker Space to Hugging Face Spaces.

Usage:
    set HF_TOKEN=hf_xxx  # or run `hf auth login`
    python deploy/hf_space/deploy_hf_space.py --repo-id xinyuran/extract-agent-demo
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile


IGNORE_PATTERNS = shutil.ignore_patterns(
    ".git",
    ".gitignore",
    ".claude",
    ".cursor",
    ".understand-anything",
    ".env",
    ".env.*",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    "no_upload",
    "extract_agent_output",
    "data_*",
    "deploy",
    "docs",
    "tests",
    "imgs",
    "AGENTS.md",
    "README_EN.md",
    "run_vllm.sh",
    "*.sqlite",
    "*.sqlite-shm",
    "*.sqlite-wal",
)


def build_staging_dir(project_root: Path, staging_dir: Path) -> None:
    shutil.copytree(project_root, staging_dir, ignore=IGNORE_PATTERNS, dirs_exist_ok=True)
    space_readme = project_root / "deploy" / "hf_space" / "README.md"
    shutil.copy2(space_readme, staging_dir / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Extract Agent Docker Space to Hugging Face Spaces")
    parser.add_argument("--repo-id", default="xinyuran/extract-agent-demo", help="HF Space repo id (user/space-name)")
    parser.add_argument("--private", action="store_true", help="Create Space as private")
    parser.add_argument("--dry-run", action="store_true", help="Only build local staging directory without uploading")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "space"
        build_staging_dir(project_root, staging)
        file_count = sum(1 for p in staging.rglob("*") if p.is_file())
        print(f"Staged {file_count} files from {project_root}")
        if args.dry_run:
            print("Dry-run complete (no network upload performed).")
            return

        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy Extract Agent interactive Docker Space demo",
        )
        print(f"Deployed successfully: https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
