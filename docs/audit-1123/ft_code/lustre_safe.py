"""Skip result files a drained node still holds a Lustre lock on (17 Nov 2026).
Nodes that drained with "Kill task failed" keep their writers' locks: stat / open of those files blocks forever, and a reader stuck on
one is unkillable at its job's time limit, which drains the next node too. Pair job 6 (809297) lost 3 h this way.
ok(path): stat in a child that is SIGKILLed after T s (the blocked stat is killable). Known-bad files are cached for 6 h in
~/lustre_locked.txt (home, not /scratch), so a scan pays the timeout once per file.
A skipped file counts as "not written": missing_union reruns its frames, scorers drop them (and print how many files they skipped)."""
import os, subprocess, sys, time

T = 3
CACHE = os.path.expanduser("~/lustre_locked.txt")
TTL = 6 * 3600
_bad = None
skipped = []


def _load():
    global _bad
    if _bad is None:
        _bad = {}
        try:
            for l in open(CACHE):
                p, t = l.rsplit(" ", 1)
                if time.time() - float(t) < TTL:
                    _bad[p] = float(t)
        except Exception:
            pass
    return _bad


def ok(path):
    bad = _load()
    if path in bad:
        skipped.append(path)
        return False
    r = subprocess.run(["timeout", "-s", "KILL", str(T), "stat", "-c", "%s", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode == 0:
        return True
    if not os.path.lexists(path):        # plain missing file: not a lock
        return False
    bad[path] = time.time()
    skipped.append(path)
    try:
        with open(CACHE, "a") as f:
            f.write("%s %.0f\n" % (path, bad[path]))
    except Exception:
        pass
    return False


def filt(paths):
    return [p for p in paths if ok(p)]


def report(who=""):
    if skipped:
        print("lustre_safe%s: skipped %d locked file(s), e.g. %s" % (" " + who if who else "", len(skipped), skipped[0]), file=sys.stderr)
