#!/usr/bin/env python3
"""Import pinned WACV_2025 source snapshots without executing upstream code.

Only Python's standard library and Git are required.  GitHub Actions supplies
the authenticated target checkout; upstream repositories are read over public
HTTPS.  Copying and publishing are deliberately separate operations.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time


TARGET = "FCYCY444/WACV_2025"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / ".github/wacv2025-import.json"
RESULT_DIR = ROOT / "import-reports/wacv2025-results"
MAX_FILE_BYTES = 20 * 1024 * 1024
CODE_SUFFIXES = {
    ".py", ".pyx", ".pxd", ".ipynb", ".sh", ".bash", ".c", ".cc",
    ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".rs", ".go",
    ".java", ".js", ".jsx", ".ts", ".tsx", ".m", ".jl", ".r", ".f",
    ".f90", ".f95", ".swift", ".scala", ".lua", ".pl", ".rb",
}
ENV = os.environ.copy()
ENV.update({"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
GIT_OPTIONS = [
    "git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false",
    "-c", "core.symlinks=true", "-c", "filter.lfs.process=",
    "-c", "filter.lfs.clean=", "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.required=false",
]


class ImportFailure(RuntimeError):
    pass


class PublishFailure(RuntimeError):
    pass


def git(args, *, cwd=None, data=None, timeout=600, check=True):
    """No shell, hooks, LFS downloads, or upstream programs."""
    try:
        p = subprocess.run(
            GIT_OPTIONS + list(args), cwd=cwd or ROOT, input=data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ImportFailure(f"Git operation timed out after {timeout}s: {args[0]}") from exc
    if check and p.returncode:
        detail = p.stderr.decode("utf-8", "replace")[-2500:].strip()
        raise ImportFailure(f"Git {args[0]} failed ({p.returncode}): {detail}")
    return p


def git_text(args, **kwargs):
    return git(args, **kwargs).stdout.decode("utf-8", "surrogateescape").strip()


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def valid_relative(path):
    p = PurePosixPath(path)
    return bool(path) and not p.is_absolute() and not PureWindowsPath(path).is_absolute() and all(
        part not in ("", ".", "..", ".git") for part in path.split("/")
    ) and "\\" not in path and "\0" not in path


def validate_manifest(manifest):
    if manifest.get("version") != 1 or manifest.get("target") != TARGET:
        raise ImportFailure("Unexpected manifest version or target repository")
    if os.environ.get("GITHUB_REPOSITORY", TARGET).lower() != TARGET.lower():
        raise ImportFailure("This importer is restricted to its declared target repository")
    seen = set()
    for record in manifest["records"]:
        folder = record["folder"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", folder) or folder.lower() in {
            "sources", "scripts", "import-reports", ".github", ".git",
        } or folder.lower() in seen:
            raise ImportFailure(f"Unsafe or duplicate project folder: {folder!r}")
        seen.add(folder.lower())
        for key in ("repo", "resolved_repo"):
            repo = record.get(key) or record["repo"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
                raise ImportFailure(f"Invalid upstream repository: {repo!r}")
        if record["decision"] not in ("import", "link_only"):
            raise ImportFailure(f"Invalid import decision for {folder}")
        if record["decision"] == "import":
            if not re.fullmatch(r"[0-9a-f]{40}", record.get("pinned_commit", "")):
                raise ImportFailure(f"Missing exact upstream commit for {folder}")
            ref = record.get("ref", "")
            if not ref or ref.startswith("-") or git(["check-ref-format", "--branch", ref], check=False).returncode:
                raise ImportFailure(f"Invalid upstream branch for {folder}")
            if not record.get("license_checks"):
                raise ImportFailure(f"Missing audited license evidence for {folder}")
            for item in record["license_checks"]:
                if not valid_relative(item["path"]) or not re.fullmatch(r"[0-9a-f]{40}", item["sha"]):
                    raise ImportFailure(f"Invalid license check for {folder}")
        for path in record.get("scope_paths", []):
            if not valid_relative(path):
                raise ImportFailure(f"Unsafe sparse path for {folder}: {path!r}")


def fingerprint(record):
    keys = ("repo", "resolved_repo", "ref", "pinned_commit", "scope_paths", "license_checks")
    payload = {key: record.get(key) for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def in_scope(path, scopes):
    return not scopes or "/" not in path or any(path == s or path.startswith(s + "/") for s in scopes)


def is_code(path):
    return PurePosixPath(path).suffix.lower() in CODE_SUFFIXES


def tracked_entries(repo, scopes=None):
    output = git(["ls-files", "--stage", "-z"], cwd=repo).stdout
    entries = []
    for entry in output.split(b"\0"):
        if not entry:
            continue
        header, path = entry.split(b"\t", 1)
        mode, sha, stage = header.decode("ascii").split()
        name = path.decode("utf-8", "surrogateescape")
        # Sparse indexes may still list the whole repository. Paths that are
        # not being copied must not invalidate the selected source subtree.
        if not in_scope(name, scopes or []):
            continue
        if stage != "0" or not valid_relative(name):
            raise ImportFailure(f"Unsafe or unmerged upstream path: {name!r}")
        entries.append({"path": name, "sha": sha, "mode": mode})
    return entries


def read_tracked(path, mode):
    info = path.lstat()
    if mode == "120000":
        if not stat.S_ISLNK(info.st_mode):
            raise ImportFailure(f"Expected symbolic link: {path.name}")
        return os.fsencode(os.readlink(path))
    if not stat.S_ISREG(info.st_mode):
        raise ImportFailure(f"Expected regular file: {path.name}")
    return path.read_bytes()


def safe_symlink(source, clone_root, raw_target):
    target = os.fsdecode(raw_target)
    if not target or PurePosixPath(target).is_absolute() or PureWindowsPath(target).is_absolute():
        return False
    try:
        source.resolve(strict=False).relative_to(clone_root.resolve())
        return True
    except (ValueError, RuntimeError, OSError):
        return False


def unique_metadata_name(stage, preferred):
    if not os.path.lexists(stage / preferred):
        return preferred
    candidate = "IMPORT_" + preferred
    n = 2
    while os.path.lexists(stage / candidate):
        p = PurePosixPath(preferred)
        candidate = f"IMPORT_{p.stem}_{n}{p.suffix}"
        n += 1
    return candidate


def provenance(record, result, checked_on):
    status = "已导入实际源码快照" if result["status"] == "imported" else "仅保留来源链接"
    lines = [f"# {record['folder']} — 来源与导入状态", "", f"**当前状态：{status}。**", "",
             f"- 原仓库：https://github.com/{record['repo']}",
             f"- 核查日期：{checked_on}", f"- 论文编号：{', '.join(record.get('paper_ids', []))}",
             f"- 研究方向：{'、'.join(record.get('directions', []))}",
             f"- 许可：{record.get('license_label', 'unverified')}"]
    if record.get("resolved_repo") and record["resolved_repo"].lower() != record["repo"].lower():
        lines += [f"- 当前有效仓库：https://github.com/{record['resolved_repo']}"]
    notes = record.get("license_notes")
    if notes:
        lines += ["", "## 许可说明", "", str(notes)]
    if record.get("evidence_urls"):
        lines += ["", "核查依据：", ""]
        lines.extend(f"- {url}" for url in record["evidence_urls"])
    attribution = record.get("required_attribution")
    if attribution:
        lines += ["", "## 上游要求的署名", "", str(attribution)]
    supplement = record.get("license_supplement")
    if supplement:
        lines += ["", "## 补充许可原文及依据", "", str(supplement)]
    if result["status"] == "imported":
        scope = ", ".join(record.get("scope_paths", [])) or "整个仓库的已跟踪文件"
        lines += ["", "## 实际快照", "", f"- 上游分支：`{record['ref']}`",
                  f"- 固定提交：`{record['pinned_commit']}`", f"- 导入范围：{scope}。指定子目录时，同时保留根目录文件。",
                  f"- 已复制上游文件：{result['source_file_count']}；其中代码文件：{result['code_file_count']}。",
                  "- 上游源码按字节保留；未运行其安装、训练或其他程序。",
                  "- 超过 20 MiB 的文件、Git LFS 指针及对象、子模块和指向项目外部的软链接不在本快照内。",
                  f"- 逐文件 SHA、实际省略项及统计：[`导入记录`](../import-reports/wacv2025-results/{record['folder']}.json)。"]
    else:
        lines += ["", "本次未复制作者代码，原因见上方许可说明；本目录仅保存来源信息。"]
    entries = record.get("source_entries", {})
    if entries:
        lines += ["", "## 原始输入清单（存档）", "", "以下文字保留上传清单的原貌，其中“待下载”等历史描述不代表当前状态；以本页顶部及导入记录为准。"]
        for direction, entry in entries.items():
            lines += ["", f"### {direction}", "", entry]
    return "\n".join(lines) + "\n"


def prepare_snapshot(record, checked_on):
    """Return a complete temporary directory and result; never touch destination."""
    stage = Path(tempfile.mkdtemp(prefix=".wacv2025-stage-", dir=ROOT))
    try:
        with tempfile.TemporaryDirectory(prefix="wacv2025-upstream-") as tmp:
            clone = Path(tmp) / "upstream"
            repo = record.get("resolved_repo") or record["repo"]
            for attempt in range(3):
                try:
                    git(["clone", "--quiet", "--depth", "1", "--single-branch", "--branch", record["ref"],
                         "--filter=blob:none", "--no-checkout", "https://github.com/" + repo + ".git", str(clone)], timeout=600)
                    break
                except ImportFailure:
                    shutil.rmtree(clone, ignore_errors=True)
                    if attempt == 2:
                        raise
                    time.sleep(3 * (attempt + 1))
            pin = record["pinned_commit"]
            if git_text(["rev-parse", "HEAD"], cwd=clone) != pin:
                git(["fetch", "--quiet", "--depth", "1", "origin", pin], cwd=clone, timeout=600)
            scopes = record.get("scope_paths", [])
            if scopes:
                git(["sparse-checkout", "init", "--cone"], cwd=clone)
                git(["sparse-checkout", "set", "--cone", "--"] + scopes, cwd=clone)
            git(["checkout", "--quiet", "--detach", pin], cwd=clone, timeout=600)
            if git_text(["rev-parse", "HEAD"], cwd=clone) != pin:
                raise ImportFailure("Checked-out commit does not match the audited pin")
            entries = tracked_entries(clone, scopes)
            entry_by_path = {entry["path"]: entry for entry in entries}
            for check in record["license_checks"]:
                path = clone / check["path"]
                entry = entry_by_path.get(check["path"])
                if (not entry or entry["mode"] not in ("100644", "100755")
                        or path.is_symlink() or not path.is_file() or not in_scope(check["path"], scopes)):
                    raise ImportFailure(f"Audited license not present in snapshot scope: {check['path']}")
                # Verify the license at this commit/path, not an old object that
                # may still be available in the clone.  Its actual bytes are
                # checked again in the copy loop below.
                if entry["sha"] != check["sha"]:
                    raise ImportFailure(f"Audited license changed: {check['path']}")
            copied, omitted = [], []
            for entry in entries:
                path, mode = entry["path"], entry["mode"]
                if not in_scope(path, scopes):
                    continue
                src = clone / path
                reason = None
                if mode == "160000":
                    reason = "submodule"
                elif mode not in ("100644", "100755", "120000"):
                    reason = "unsupported_git_mode"
                elif not os.path.lexists(src):
                    raise ImportFailure(f"Tracked in-scope file is missing: {path}")
                elif src.lstat().st_size > MAX_FILE_BYTES:
                    reason = "file_exceeds_20_MiB"
                if reason:
                    omitted.append({**entry, "reason": reason})
                    continue
                data = read_tracked(src, mode)
                if blob_sha(data) != entry["sha"]:
                    # Attributes such as eol=crlf, ident, or encoding may
                    # transform a working-tree file even with autocrlf=false.
                    # Preserve the committed blob rather than the conversion.
                    data = git(["cat-file", "blob", entry["sha"]], cwd=clone).stdout
                    if blob_sha(data) != entry["sha"]:
                        raise ImportFailure(f"Could not recover original blob bytes: {path}")
                    if len(data) > MAX_FILE_BYTES:
                        omitted.append({**entry, "reason": "file_exceeds_20_MiB"})
                        continue
                if data.startswith(b"version https://git-lfs.github.com/spec/v1\n") or data.startswith(b"version https://git-lfs.github.com/spec/v1\r\n"):
                    omitted.append({**entry, "reason": "git_lfs_pointer"})
                    continue
                if mode == "120000" and not safe_symlink(src, clone, data):
                    omitted.append({**entry, "reason": "external_or_unsafe_symlink"})
                    continue
                dst = stage / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                if mode == "120000":
                    os.symlink(os.fsdecode(data), dst)
                else:
                    dst.write_bytes(data)
                    dst.chmod(0o755 if mode == "100755" else 0o644)
                copied.append({**entry, "bytes": len(data)})
            code = [f for f in copied if is_code(f["path"]) and f["mode"] != "120000"]
            if not code:
                raise ImportFailure("Snapshot contains no actual code files; refusing to mark it imported")
            # A license itself must never be omitted by a generic exclusion rule.
            for check in record["license_checks"]:
                if check["path"] not in {f["path"] for f in copied}:
                    raise ImportFailure(f"Audited license was omitted: {check['path']}")
            examples = sorted(code, key=lambda f: (not f["path"].endswith(".py"), "/test" in f["path"], f["path"].count("/"), f["path"]))
            result = {
                "folder": record["folder"], "repo": record["repo"], "resolved_repo": repo,
                "status": "imported", "upstream_commit": pin, "ref": record["ref"],
                "checked_on": checked_on, "manifest_fingerprint": fingerprint(record),
                "scope_paths": scopes, "license_label": record["license_label"],
                "source_file_count": len(copied), "code_file_count": len(code),
                "source_bytes": sum(f["bytes"] for f in copied), "example_file": examples[0]["path"],
                "omitted": omitted, "files": copied, "metadata_files": [],
            }
            source_name = unique_metadata_name(stage, "SOURCE.md")
            (stage / source_name).write_text(provenance(record, result, checked_on), encoding="utf-8")
            result["provenance_file"] = source_name
            commit_name = unique_metadata_name(stage, "UPSTREAM_COMMIT.txt")
            (stage / commit_name).write_text(
                f"Original source: https://github.com/{record['repo']}\nResolved source: https://github.com/{repo}\n"
                f"Imported upstream SHA: {pin}\nBranch: {record['ref']}\n"
                f"Scope: {', '.join(scopes) or 'all tracked files'}\nSnapshot checked on: {checked_on}\n",
                encoding="utf-8",
            )
            result["metadata_files"] = [source_name, commit_name]
            if source_name != "SOURCE.md" or commit_name != "UPSTREAM_COMMIT.txt":
                result["metadata_conflict_note"] = "上游同名文件保留原路径；新增导入元数据使用 IMPORT_ 文件名。"
            return stage, result
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def expected_crlf_checkout(path, entry, data):
    """Allow only Git's explicit LF-to-CRLF checkout conversion, not edits.

    Read object data without --filters: no clean/smudge program can execute.
    Both committed tree and index must still contain the recorded source blob.
    """
    if entry["mode"] not in ("100644", "100755"):
        return False
    relative = path.relative_to(ROOT).as_posix()
    indexed = git(["ls-files", "--stage", "-z", "--", relative]).stdout
    expected_index = (entry["mode"] + " " + entry["sha"] + " 0\t").encode() + os.fsencode(relative) + b"\0"
    if indexed != expected_index:
        return False
    tree = git(["ls-tree", "-z", "HEAD", "--", relative]).stdout
    expected_tree = (entry["mode"] + " blob " + entry["sha"] + "\t").encode() + os.fsencode(relative) + b"\0"
    if tree != expected_tree:
        return False
    attrs = git(["check-attr", "-z", "text", "eol", "--", relative]).stdout.split(b"\0")
    attributes = {attrs[i + 1]: attrs[i + 2] for i in range(0, len(attrs) - 1, 3)}
    if attributes.get(b"eol") != b"crlf" or attributes.get(b"text") == b"unset":
        return False
    raw = git(["cat-file", "blob", entry["sha"]]).stdout
    return (blob_sha(raw) == entry["sha"] and b"\r" not in raw and b"\0" not in raw
            and raw.replace(b"\n", b"\r\n") == data)


def verify_existing(record, result):
    if result.get("status") != "imported" or result.get("manifest_fingerprint") != fingerprint(record):
        return False
    folder = ROOT / record["folder"]
    if folder.is_symlink() or not folder.is_dir():
        raise ImportFailure("Existing snapshot directory is missing or is a symlink")
    files = result.get("files", [])
    if not files or len(files) != result.get("source_file_count") or sum(is_code(f["path"]) and f["mode"] != "120000" for f in files) != result.get("code_file_count"):
        raise ImportFailure("Existing snapshot file counts do not match its result")
    for entry in files:
        path = folder / entry["path"]
        try:
            data = read_tracked(path, entry["mode"])
        except OSError as exc:
            raise ImportFailure(f"Existing snapshot file is missing: {entry['path']}") from exc
        mode_changed = (entry["mode"] in ("100644", "100755")
                        and bool(path.stat().st_mode & 0o111) != (entry["mode"] == "100755"))
        if mode_changed or (blob_sha(data) != entry["sha"] and not expected_crlf_checkout(path, entry, data)):
            raise ImportFailure(f"Existing snapshot was edited; refusing to overwrite: {entry['path']}")
    verified_by_path = {entry["path"]: entry for entry in files}
    for check in record["license_checks"]:
        path = folder / check["path"]
        entry = verified_by_path.get(check["path"])
        if (not entry or entry["sha"] != check["sha"] or entry["mode"] not in ("100644", "100755")
                or path.is_symlink() or not path.is_file()):
            raise ImportFailure(f"Existing audited license does not match: {check['path']}")
    for path in result.get("metadata_files", []):
        if (folder / path).is_symlink() or not (folder / path).is_file():
            raise ImportFailure("Existing snapshot metadata is missing or unsafe")
    return True


def assert_unimported_destination(folder):
    path = ROOT / folder
    if path.is_symlink():
        raise ImportFailure("Destination folder is a symlink")
    if path.exists():
        if not path.is_dir() or any(p.name != "SOURCE.md" or p.is_symlink() or not p.is_file() for p in path.iterdir()):
            raise ImportFailure("Destination contains unrecognized files; refusing to overwrite user content")


def git_quote(path):
    raw = os.fsencode(path)
    # Git's C-style quoted path syntax; no shell is involved.
    return b'"' + b"".join(bytes([c]) if 32 <= c < 127 and c not in (34, 92) else (b"\\%03o" % c) for c in raw) + b'"'


def stage_exact(paths):
    """Write raw blobs and index entries, bypassing .gitattributes clean filters."""
    regular, links = [], []
    for relative in sorted(set(paths)):
        if not valid_relative(relative):
            raise PublishFailure(f"Unsafe staged path: {relative!r}")
        path = ROOT / relative
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            links.append((relative, path))
        elif stat.S_ISREG(mode):
            regular.append((relative, path, "100755" if mode & 0o111 else "100644"))
        else:
            raise PublishFailure(f"Cannot stage non-file: {relative}")
    entries = []
    for start in range(0, len(regular), 1000):
        chunk = regular[start:start + 1000]
        data = b"\n".join(git_quote(str(path)) for _, path, _ in chunk) + b"\n"
        hashes = git(["hash-object", "-w", "--no-filters", "--stdin-paths"], data=data).stdout.decode("ascii").splitlines()
        if len(hashes) != len(chunk):
            raise PublishFailure("Git did not write all staged blobs")
        entries.extend((relative, sha, mode) for (relative, _, mode), sha in zip(chunk, hashes))
    for relative, path in links:
        sha = git_text(["hash-object", "-w", "--stdin"], data=os.fsencode(os.readlink(path)))
        entries.append((relative, sha, "120000"))
    data = b"".join(mode.encode() + b" " + sha.encode() + b"\t" + os.fsencode(path) + b"\0" for path, sha, mode in entries)
    if data:
        git(["update-index", "-z", "--index-info"], data=data)


def commit_and_push(paths, message):
    if git(["diff", "--cached", "--quiet"], check=False).returncode:
        raise PublishFailure("Unexpected staged changes; stopping to preserve them")
    parent = git_text(["rev-parse", "HEAD"])
    stage_exact(paths)
    if git(["diff", "--cached", "--quiet"], check=False).returncode == 0:
        return
    git(["commit", "--quiet", "-m", message], timeout=180)
    head = git_text(["rev-parse", "HEAD"])
    for attempt in range(4):
        response = git(["push", "origin", "HEAD:main"], check=False, timeout=600)
        if response.returncode == 0:
            return
        remote = git_text(["ls-remote", "origin", "refs/heads/main"], timeout=120).split()
        remote_head = remote[0] if remote else None
        if remote_head == head:
            return
        if remote_head != parent:
            raise PublishFailure("Remote main changed concurrently; no force-push or rebase was attempted")
        if attempt != 3:
            time.sleep(5 * (attempt + 1))
    raise PublishFailure("Unable to push after bounded retries; local commit retained")


def link_only_result(record, checked_on):
    return {"folder": record["folder"], "repo": record["repo"], "status": "link_only",
            "resolved_repo": record.get("resolved_repo") or record["repo"],
            "checked_on": checked_on, "license_label": record["license_label"],
            "reason": record.get("license_notes") or "项目级再分发许可尚未核实。",
            "source_file_count": 0, "code_file_count": 0, "omitted": [], "provenance_file": "SOURCE.md"}


def markdown_cell(value):
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def write_final_reports(manifest, results):
    records = manifest["records"]
    imported = [r for r in results if r["status"] == "imported"]
    links = [r for r in results if r["status"] == "link_only"]
    failed = [r for r in results if r["status"] == "failed"]
    files = sum(r.get("source_file_count", 0) for r in imported)
    code = sum(r.get("code_file_count", 0) for r in imported)
    omitted = sum(len(r.get("omitted", [])) for r in imported)
    by_folder = {r["folder"]: r for r in results}
    counts = f"已导入 **{len(imported)}** 个实际源码快照；**{len(links)}** 个项目仅保留来源链接；**{len(failed)}** 个导入失败。"
    exclusions = "快照不包含 Git 历史、外部下载的模型权重/数据集、Git LFS 对象、子模块内容、超过 20 MiB 的文件及不安全的软链接。未运行任何上游安装、训练或推理程序；成功导入表示源码文件与固定提交相符，不表示已完成运行复现。"
    scope_lines = [f"- `{r['folder']}`：仅 `{ '`, `'.join(r['scope_paths']) }` 子目录及仓库根目录文件。" for r in records if r.get("scope_paths") and r["decision"] == "import"]
    lines = ["# WACV_2025 源码导入报告", "", f"核查日期：{manifest['checked_on']}。", "", counts, "",
             f"已复制 **{files:,}** 个上游文件，其中 **{code:,}** 个代码文件；省略 **{omitted}** 个文件或子模块项。生成的来源说明和提交记录不计入这些数字。", "",
             "代码文件按源码、脚本和 notebook 扩展名统计；上游文件总数包含原有 README、许可证、配置等。", "",
             "## 导入范围与排除项", "", exclusions, "", *scope_lines, "",
             "其余成功项目保留整个仓库的已跟踪文件，并应用上述排除规则。", "",
             "## 项目结果", "", "| 项目 | 状态 | 上游文件 | 代码文件 | 固定提交 / 原因 |", "|---|---|---:|---:|---|"]
    for record in records:
        r = by_folder[record["folder"]]
        label = {"imported": "已导入", "link_only": "仅链接", "failed": "失败"}[r["status"]]
        detail = f"`{r['upstream_commit']}`" if r["status"] == "imported" else markdown_cell(r.get("reason"))
        lines.append(f"| [{record['folder']}](wacv2025-results/{record['folder']}.json) | {label} | {r.get('source_file_count', 0)} | {r.get('code_file_count', 0)} | {detail} |")
    lines += ["", "## 逐项省略记录", "", "具体路径、原因及原 blob SHA 见各项目 JSON 记录的 `omitted` 字段；`files` 字段列出实际复制的全部文件和原始 blob SHA。"]
    report_path = ROOT / "import-reports/wacv2025-import.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fields = ["folder", "repo", "resolved_repo", "status", "paper_ids", "directions", "license", "ref", "upstream_commit", "scope_paths", "source_file_count", "code_file_count", "example_file", "reason"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for record in records:
        r = by_folder[record["folder"]]
        writer.writerow({"folder": record["folder"], "repo": "https://github.com/" + record["repo"],
                         "resolved_repo": "https://github.com/" + (record.get("resolved_repo") or record["repo"]), "status": r["status"],
                         "paper_ids": ";".join(record.get("paper_ids", [])), "directions": ";".join(record.get("directions", [])),
                         "license": record["license_label"], "ref": record.get("ref", ""), "upstream_commit": r.get("upstream_commit", ""),
                         "scope_paths": ";".join(record.get("scope_paths", [])), "source_file_count": r.get("source_file_count", 0),
                         "code_file_count": r.get("code_file_count", 0), "example_file": r.get("example_file", ""), "reason": r.get("reason", "")})
    (ROOT / "projects.csv").write_text(output.getvalue(), encoding="utf-8")
    unverified = ["# 仅保留来源的项目", "", f"以下 **{len(links)}** 个项目仅保留来源链接，未复制作者代码；各项具体原因列于表中。", "",
                  "| 项目 | 原仓库 / 当前有效仓库 | 核查结果 |", "|---|---|---|"]
    for r in links:
        repo_link = f"[{r['repo']}](https://github.com/{r['repo']})"
        resolved = r.get("resolved_repo") or r["repo"]
        if resolved.lower() != r["repo"].lower():
            repo_link += f" → [{resolved}](https://github.com/{resolved})"
        unverified.append(f"| [{r['folder']}]({r['folder']}/SOURCE.md) | {repo_link} | {markdown_cell(r.get('reason'))} |")
    (ROOT / "unverified-sources.md").write_text("\n".join(unverified) + "\n", encoding="utf-8")
    examples = imported[:6]
    readme = ["# WACV_2025 参考源码", "", "本仓库整理上传的“冠层图”和“叶面斑块”两份代码清单，保留原项目名称并合并重复仓库。", "",
              "两份清单共 **84** 条 GitHub 源码与工具记录（冠层图 38、叶面斑块 46），去重后 **64** 个仓库，合并 **20** 个重复项。另有 11 条去重后的待核实项目或源码线索，见 [待核实项目](pending-projects.md)。", "",
              f"## 当前状态（{manifest['checked_on']}）", "", counts, "",
              f"仓库已保存 **{files:,}** 个上游文件，其中 **{code:,}** 个代码文件。实际源码保存状态见下表和导入报告。", "",
              "- [完整导入报告](import-reports/wacv2025-import.md)", "- [项目清单与状态 CSV](projects.csv)",
              "- [仅保留来源链接的项目及原因](unverified-sources.md)",
              "- 原始清单：[冠层图](sources/冠层图.md)、[叶面斑块](sources/叶面斑块.md)", "",
              "## 可直接查看的源码", ""]
    for r in examples:
        path = r["folder"] + "/" + r["example_file"]
        readme.append(f"- [{path}]({path})")
    if failed:
        readme += ["", "## 仍未完成的导入", ""]
        readme.extend(f"- `{r['folder']}`：{r.get('reason', '')}" for r in failed)
    readme += ["", "## 保存方式", "", "每个已导入项目保存原有代码、README、许可证及相关说明，并记录上游固定提交。所有项目按原仓库名建目录；没有用 Git 子模块或空索引代替已标记成功的源码快照。", "",
               "每个项目的 `SOURCE.md` 和 `UPSTREAM_COMMIT.txt` 给出来源、范围和提交。若上游已经占用这些名称，会保留上游原文件，并将新增说明写为 `IMPORT_*` 文件；准确路径见逐项目 JSON。", "",
               exclusions, "", "为控制大型综合仓库的体积，以下项目使用指定范围：", "", *scope_lines, "",
               "各项目仍遵循其原有许可证及第三方例外。非商业、署名或 ShareAlike 等条件保留在对应目录的许可文件和来源说明中；本汇总仓库未统一改变这些许可。", "",
               "原始上传清单中的“待下载”文字作为历史输入保留，当前状态以本 README、`projects.csv` 和导入报告为准。"]
    (ROOT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return ["README.md", "projects.csv", "unverified-sources.md", "import-reports/wacv2025-import.md"], len(failed)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    if git_text(["branch", "--show-current"]) not in ("", "main"):
        raise ImportFailure("Expected main or its detached checkout")
    if git(["diff", "--cached", "--quiet"], check=False).returncode:
        raise PublishFailure("Target index is not clean at startup")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results, final_paths = [], []
    total = len(manifest["records"])
    for index, record in enumerate(manifest["records"], 1):
        folder = record["folder"]
        result_path = RESULT_DIR / (folder + ".json")
        result_relative = result_path.relative_to(ROOT).as_posix()
        print(f"[{index}/{total}] {folder}: {record['decision']}", flush=True)
        if record["decision"] == "link_only":
            assert_unimported_destination(folder)
            result = link_only_result(record, manifest["checked_on"])
            (ROOT / folder).mkdir(exist_ok=True)
            (ROOT / folder / "SOURCE.md").write_text(provenance(record, result, manifest["checked_on"]), encoding="utf-8")
            write_json(result_path, result)
            final_paths.extend([folder + "/SOURCE.md", result_relative])
            results.append(result)
            continue
        stage = None
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
            if existing and verify_existing(record, existing):
                print(f"  verified existing snapshot: {existing['code_file_count']} code files", flush=True)
                results.append(existing)
                continue
            assert_unimported_destination(folder)
            stage, result = prepare_snapshot(record, manifest["checked_on"])
            destination = ROOT / folder
            if destination.exists():
                # Only the original provenance file can be here; validated above.
                shutil.rmtree(destination)
            stage.rename(destination)
            stage = None
            write_json(result_path, result)
        except (ImportFailure, OSError, ValueError, KeyError) as exc:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            result = {"folder": folder, "repo": record["repo"], "status": "failed", "reason": str(exc),
                      "checked_on": manifest["checked_on"], "expected_commit": record.get("pinned_commit"),
                      "source_file_count": 0, "code_file_count": 0, "omitted": []}
            write_json(result_path, result)
            print(f"  FAILED: {exc}", flush=True)
            commit_and_push([result_relative], f"Record WACV_2025 import failure: {folder}")
            results.append(result)
            continue
        paths = [folder + "/" + entry["path"] for entry in result["files"]]
        paths += [folder + "/" + name for name in result["metadata_files"]] + [result_relative]
        commit_and_push(paths, f"Import WACV_2025 source snapshot: {folder}")
        print(f"  published {result['source_file_count']} upstream files; {result['code_file_count']} code files; {len(result['omitted'])} omissions", flush=True)
        results.append(result)
    reports, failed = write_final_reports(manifest, results)
    commit_and_push(final_paths + reports, "Finalize WACV_2025 source imports and verified project statuses")
    imported = sum(r["status"] == "imported" for r in results)
    print(f"Finished: imported={imported}, link_only={sum(r['status'] == 'link_only' for r in results)}, failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportFailure, PublishFailure, OSError, ValueError) as exc:
        print(f"IMPORT STOPPED: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
