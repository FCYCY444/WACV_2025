#!/usr/bin/env python3
"""Pin specified upstream refs and audit redistribution grants before copying.
No upstream program is executed. Fail closed for unknown/custom grants.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, re, shutil, tempfile
from import_wacv2025 import (
    ROOT, MANIFEST, TARGET, git, git_text, blob_sha, write_json, validate_manifest,
    commit_and_push, valid_relative, ImportFailure
)

# Exact license blobs independently inspected at their listed upstream refs.
# Only the exact inspected text is accepted under these custom-license rules.
CUSTOM = {
    "be3f7b28e564e7dd05eaf59d64adba1a4065ac0e": ("AGPL-3.0", "Verified exact AGPL-3.0 license text. Preserve original copyright, license and notices; source distribution and network-use obligations remain applicable."),
    "f288702d2fa16d3cdf0035b15a9fcbc552cd88e7": ("GPL-3.0", "Verified exact GPL-3.0 license text. Preserve original copyright, license and source distribution obligations."),
    "92b370f0e0e1b91cf8baf5d0f78c56a9824c39f1": ("GPL-3.0", "Verified exact GPL-3.0 license text. Preserve original copyright and source distribution obligations."),
    "b7aecd045caf08d6fbab64d839e447c3146347f7": ("CC-BY-NC-4.0", "LoMaR exact license permits sharing for noncommercial purposes; preserve attribution, license, copyright and disclaimers. License: https://creativecommons.org/licenses/by-nc/4.0/. Research-only archive."),
    "cbe5ad1670406e4402217edfb82d2c56af7e8631": ("CC-BY-NC-SA-4.0", "TimberVision exact license permits noncommercial sharing; preserve attribution, license and disclaimers and apply ShareAlike to adaptations. License: https://creativecommons.org/licenses/by-nc-sa/4.0/. Research-only archive."),
    "fc499a762021e7edcec2d7ecfb0d9148d949a53c": ("CC-BY-NC-4.0", "WeCoLoRA exact license permits noncommercial sharing; retain attribution and license. License: https://creativecommons.org/licenses/by-nc/4.0/. Research-only archive."),
    "52bd1459bd805f5a715e4975287d84c44201a79e": ("CC-BY-4.0", "TokenRecycling exact license permits sharing and adaptation with attribution and notice preservation. License: https://creativecommons.org/licenses/by/4.0/."),
    "7afbfa7ca6c28a2f8555d32facf1597a8be69c16": ("NVIDIA Source Code License for SemPLeS (noncommercial)", "Sections 2.1 and 3.1 permit redistribution under the original license with complete license and unmodified notices. Section 3.3 restricts use to noncommercial research or evaluation. Preserve all terms; do not relicense."),
}
LICENSE_NAME = re.compile(r"^(?:licen[cs]e|copying)(?:\.(?:txt|md|rst|markdown))?$", re.I)

def classify(raw, sha):
    if sha in CUSTOM:
        return CUSTOM[sha]
    t = " ".join(raw.decode("utf-8", "replace").lower().split())
    # Reject unfamiliar additional restrictions even when a standard license
    # excerpt also appears.
    if re.search(r"non[- ]?commercial|research (?:purposes? )?only|academic (?:purposes? )?only|not (?:be )?redistributed|redistribution (?:is )?(?:prohibited|forbidden)|all rights reserved and no", t):
        return None
    if ("apache license" in t and "version 2.0" in t and
        "you may reproduce and distribute copies of the work" in t and
        "end of terms and conditions" in t and len(t) < 15500):
        return ("Apache-2.0", "Retain the original license, copyright and NOTICE files; preserve third-party license exceptions.")
    if ("permission is hereby granted, free of charge" in t and
        "to deal in the software without restriction" in t and
        "distribute" in t and "the above copyright notice and this permission notice" in t and
        "the software is provided" in t and len(t) < 3500):
        return ("MIT", "Retain original copyright and permission notice.")
    if ("redistribution and use in source and binary forms, with or without modification, are permitted" in t and
        "redistributions of source code must retain" in t and
        "redistributions in binary form must reproduce" in t and
        "this software is provided" in t and len(t) < 4200):
        return ("BSD (see original terms)", "Retain copyright, all redistribution conditions and disclaimer; no endorsement.")
    if ("gnu general public license" in t and "version 3, 29 june 2007" in t and
        "you may convey verbatim copies" in t and "end of terms and conditions" in t):
        return ("GPL-3.0 (see original terms)", "Retain license, copyright, and corresponding source; upstream license and downstream obligations continue to apply.")
    if ("gnu general public license" in t and "version 2, june 1991" in t and
        "you may copy and distribute verbatim copies" in t and "end of terms and conditions" in t):
        return ("GPL-2.0 (see original terms)", "Retain license, copyright, and corresponding source; upstream license and downstream obligations continue to apply.")
    if ("mozilla public license" in t and "version 2.0" in t and
        "distribution of source form" in t and "you must inform recipients" in t):
        return ("MPL-2.0", "Retain license and source-form notice requirements.")
    return None

def tree_entries(clone, ref):
    out = git(["ls-tree", "-z", ref], cwd=clone, timeout=120).stdout
    items = []
    for row in out.split(b"\0"):
        if not row:
            continue
        head, path = row.split(b"\t", 1)
        mode, kind, sha = head.decode("ascii").split()
        items.append((path.decode("utf-8", "surrogateescape"), mode, kind, sha))
    return items

def audit(record):
    r = dict(record)
    if r.get("audit_status"):
        return r
    r["decision"] = "link_only"
    r["license_label"] = "unverified"
    r["license_checks"] = []
    r["evidence_urls"] = ["https://github.com/" + r["repo"] + "/tree/" + r["ref"]]
    try:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", r["repo"]):
            raise ImportFailure("Unsafe repository identifier")
        if git(["check-ref-format", "--branch", r["ref"]], check=False).returncode:
            raise ImportFailure("Unsafe upstream ref")
        with tempfile.TemporaryDirectory(prefix="wacv2025-license-") as td:
            clone = Path(td) / "upstream"
            git(["clone", "--quiet", "--depth", "1", "--single-branch", "--branch", r["ref"],
                 "--filter=blob:none", "--no-checkout", "https://github.com/" + r["repo"] + ".git", str(clone)],
                timeout=180)
            pin = git_text(["rev-parse", "HEAD"], cwd=clone)
            if not re.fullmatch("[0-9a-f]{40}", pin):
                raise ImportFailure("Unexpected commit SHA")
            r["pinned_commit"] = pin
            r["evidence_urls"] = ["https://github.com/" + r["repo"] + "/tree/" + pin]
            entries = tree_entries(clone, pin)
            # For the multi-project repositories inspect the scoped license
            # as well as the root grant; a scoped restrictive license cannot
            # be bypassed by a permissive root license.
            candidates = [(path, sha) for path, mode, kind, sha in entries
                          if kind == "blob" and mode in ("100644", "100755") and LICENSE_NAME.fullmatch(path)]
            for scope in r.get("scope_paths", []):
                match = next((x for x in entries if x[0] == scope and x[2] == "tree"), None)
                if not match:
                    raise ImportFailure("Specified source scope not present: " + scope)
                candidates.extend((scope + "/" + path, sha) for path, mode, kind, sha in tree_entries(clone, match[3])
                                  if kind == "blob" and mode in ("100644", "100755") and LICENSE_NAME.fullmatch(path))
            if not candidates:
                r["audit_status"] = "no_root_or_scoped_license"
                r["license_notes"] = "No explicit root-level or selected-module license file was found at the specified commit. Redistribution not verified; source link only."
                return r
            labels, checks, notes = [], [], []
            for path, sha in candidates:
                if not valid_relative(path):
                    raise ImportFailure("Unsafe license path")
                raw = git(["cat-file", "blob", sha], cwd=clone, timeout=90).stdout
                if blob_sha(raw) != sha:
                    raise ImportFailure("License blob hash mismatch")
                r["evidence_urls"].append("https://github.com/" + r["repo"] + "/blob/" + pin + "/" + path)
                label = classify(raw, sha)
                if not label:
                    r["audit_status"] = "license_requires_manual_review"
                    r["license_notes"] = "License at " + path + " is not an independently reviewed exact custom grant or a recognized standard redistribution grant. Source link only; manual review needed."
                    return r
                labels.append(label[0]); notes.append(label[1]); checks.append({"path":path,"sha":sha})
            r["decision"] = "import"
            r["license_checks"] = checks
            r["license_label"] = "; ".join(dict.fromkeys(labels))
            r["license_notes"] = " ".join(dict.fromkeys(notes)) + " This is a noncommercial research reference archive; all upstream licenses and third-party notices remain applicable."
            r["audit_status"] = "redistribution_grant_identified"
            return r
    except (ImportFailure, OSError, ValueError, KeyError) as exc:
        r["audit_status"] = "upstream_audit_error"
        r["license_notes"] = "Unable to complete upstream/ref/license audit: " + str(exc)[:1000] + ". No source copied."
        return r

def main():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validate_manifest(m)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(audit, m["records"]))
    m["records"] = results
    validate_manifest(m)
    write_json(MANIFEST, m)
    commit_and_push([MANIFEST.relative_to(ROOT).as_posix()], "Pin ICCV upstream commits and record redistribution license evidence")
    for r in results:
        print(r["folder"], r["audit_status"], r["license_label"], r.get("pinned_commit", ""), flush=True)
    print("AUDIT COMPLETE:", sum(r["decision"] == "import" for r in results), "eligible source snapshots", flush=True)
if __name__ == "__main__":
    main()
