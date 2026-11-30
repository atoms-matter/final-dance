"""Three-way merge of the abstention branch into PARAM's repo_v3 (teammates' un-versioned copy of full_v): base 8142b85, theirs repo_v3, ours
the full_v_abstention worktree. Conflicts are all 'both sides added code': keep both. Output: merged_v3/ (files overwritten in place)."""
import re, subprocess, shutil, os
S = os.environ.get("SCRATCH", "/tmp/merge_v3")   # a folder holding base_8142b85/ (git archive 8142b85), repo_v3/ (a copy of PARAM full_v/repo_v3) and merged_v3/ (output)
B, V, O, M = f"{S}/base_8142b85", f"{S}/repo_v3", os.environ.get("OURS", os.getcwd()), f"{S}/merged_v3"
def merge(f):
    return subprocess.run(["git", "merge-file", "-p", "-L", "OURS", "-L", "BASE", "-L", "THEIRS", f"{O}/{f}", f"{B}/{f}", f"{V}/{f}"], capture_output=True, text=True).stdout
def resolve(f, fixes):
    txt = merge(f)
    pat = re.compile(r"<<<<<<< OURS\n(.*?)=======\n(.*?)>>>>>>> THEIRS\n", re.S)
    hs = list(pat.finditer(txt))
    assert len(hs) == len(fixes), (f, len(hs), len(fixes))
    it = iter(fixes)
    out = pat.sub(lambda m: next(it)(m.group(1), m.group(2)), txt)
    assert "<<<<<<<" not in out and ">>>>>>>" not in out
    open(f"{M}/{f}", "w").write(out)
    print("resolved", f, len(hs), "hunks")
shutil.copytree(V, M, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
open(f"{M}/nadirx/config.py", "w").write(merge("nadirx/config.py")); assert "<<<<<<<" not in open(f"{M}/nadirx/config.py").read()
resolve("nadirx/fine.py", [lambda o, t: o.replace("    return FineChain(str(ref), cfg)\n", "") + t])
resolve("tools/run_local.py", [lambda o, t: t + o,
    lambda o, t: "                            truth_xy=(gx, gy) if a.abstain_log else None, negative=a.negative,\n" + t])
resolve("nadirx/pipeline.py", [
    lambda o, t: o.replace("image=None, truth_xy=None, negative=False):", "image=None, mask=None, truth_xy=None, negative=False):"),
    lambda o, t: "        out, arec, t_fine_end = None, None, None\n" + t,
    lambda o, t: t.replace("                if s[\"spot\"] is not None:\n", "") + o,
    lambda o, t: t + o])
for f in ["abstain", "nadirx/abstain_rec.py", "fine_bs/nadir/ir_engine.py", "fine_bs/scripts/match_minima.py", "coarse/fusion.py",
          "eval/abstain_report.py", "tests/check_abstain.py", "tests/check_abstain_rec.py", "docs/handoff/abstention-port.md"]:
    src, dst = f"{O}/{f}", f"{M}/{f}"
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)
print("merged tree ready:", M)
