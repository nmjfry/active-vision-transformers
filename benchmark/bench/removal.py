"""bench remove: a model leaves the benchmark system entirely (a removed model must no longer exist anywhere in the
system, its running jobs included). Without go it only lists what would go. With go, in this order:

1. the model's jobs still queued or running, on the cluster and on the second cluster, are cancelled, and the removal waits until Slurm has let them go,
   so that no job writes after its folder is deleted. A job is the model's if its record here says so, or if Slurm's description of
   it names the model or its batch scripts' mark (dispatch.script_tag); the second cluster's jobs are submitted by hand and found the second way;
2. its files on both clusters: results (the model's own heads live there too), batch scripts, logs, crash dumps its jobs left in the
   code folders, its FLOPs records, and the second cluster's copy of its folder (unless another model was added from the same folder). A file that
   names other models too (a script run for several) loses only the lines naming it; one elsewhere is listed, not touched;
3. its files here: record, results, archived results, job records, the work folders of its small runs, its viewer files and every
   viewer file that may have been drawn from its clips or teacher side (rebuilt from the other models' files when next opened), its
   lines in Rerun's log, browser cache entries naming it (browser_cache), its entry in flops.json;
4. the pages are built again without it, and both clusters and BENCH_ROOT are searched again for anything left.

Left alone, as not the benchmark's: the folder the submitter handed over (the source given to bench add), and audit records
(archive/audit_*, audit/), which describe what the system held when the audit ran."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import shutil

from . import config, dispatch, record
from .paths import need as need_settings

HOSTS: dict[str, str] | None = None      # host -> bench folder; None: from the settings (cluster_hosts)


def cluster_hosts() -> dict[str, str]:
    """The cluster that runs the jobs, and the optional second cluster when it is set ($BENCH_ROOT/paths.json, PATHS.md)."""
    if HOSTS is not None:
        return HOSTS
    need_settings(cluster_host=config.CLUSTER_HOST, cluster_root=config.CLUSTER_ROOT)
    return {config.CLUSTER_HOST: config.CLUSTER_ROOT} | ({config.CLUSTER2_HOST: config.CLUSTER2_ROOT} if config.has_cluster2() else {})


def auth(host: str) -> str:
    return "log in to the second cluster again" if config.has_cluster2() and host == config.CLUSTER2_HOST else "log in to the cluster again"
TEXT = (".json", ".txt", ".log", ".csv", ".md", ".sbatch", ".out")
WAIT_SECONDS = 600


def model_key(model_id: str, rec: dict | None) -> str:
    """The model's name in the viewer's files (record.build), also when its record is already gone."""
    if rec:
        return rec["model_key"]
    if "@" in model_id:
        name, rest = model_id.split("@", 1)
        return re.sub(r"[^A-Za-z0-9_]", "_", f"{name}_{rest.split('~')[0]}")
    return re.sub(r"[^A-Za-z0-9_]", "_", model_id)


def names_model(name: str, key: str) -> bool:
    """A viewer file of the model: <key>__<setting>, a comparison layout <key>__<setting>__and__<other>__<setting>.rbl, or a folder
    named <key> (the viewer's files of an earlier layout)."""
    return name == key or any(part.startswith(f"{key}__") for part in name.removesuffix(".rbl").split("__and__"))


def mentions(text: str, model_id: str, key: str) -> bool:
    """The model's id anywhere, or its key as a whole name in a path or a file name."""
    return model_id in text or re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}(?=__|/|\.|\"|\s|$)", text, re.M) is not None


def job_records(model_id: str) -> list[dict]:
    folder = config.jobs_dir()
    jobs = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []
    return [job for job in jobs if job.get("model_id") == model_id]


def outermost(paths: list[Path]) -> list[Path]:
    """Existing paths, without those inside another of them."""
    found = sorted({p for p in paths if p.exists() or p.is_symlink()})
    return [p for p in found if not any(q != p and q in p.parents for q in found)]


def local_files(model_id: str, key: str) -> list[Path]:
    from . import viewer_data

    root = config.bench_root()
    jobs = job_records(model_id)
    ids = {str(job["job_id"]) for job in jobs}
    paths = [config.models_dir() / model_id, config.results_dir() / model_id, root / "archive" / model_id]
    paths += [config.jobs_dir() / f"{job_id}.json" for job_id in ids]
    if config.work_dir().is_dir():      # small runs kept aside: work/small_<task>_<job>
        paths += [p for p in config.work_dir().iterdir() if p.name.rsplit("_", 1)[-1] in ids or model_id in p.name or names_model(p.name, key)]
    paths += browser_cache(model_id, key)
    for task in viewer_data.TASKS:
        folder = config.viewer_dir() / task
        # Clips and the teacher's side come from any model's results (viewer_data.shared_file): every file of a task the model's results
        # could have lent them to goes, and is drawn again from the other models' files when someone opens it.
        if any((results / "shared").is_dir() for results in viewer_data.task_folders(model_id, task)):
            paths += [folder / kind for kind in ("base", "layers", "panel")]
        else:
            paths += [p for kind in ("layers", "panel") if (folder / kind).is_dir() for p in (folder / kind).iterdir() if names_model(p.name, key)]
        layouts = config.site_dir() / "layouts" / task
        paths += [p for p in layouts.glob("*.rbl") if names_model(p.name, key)] if layouts.is_dir() else []
    return outermost(paths)


def browser_cache(model_id: str, key: str) -> list[Path]:
    """Entries of a browser's cache that an earlier bench open let into BENCH_ROOT/.rerun/cache (the browser took Rerun's
    XDG_CACHE_HOME), holding pages and panels that name the model."""
    cache = config.bench_root() / ".rerun" / "cache"
    files = [p for p in cache.rglob("*") if p.is_file() and not p.is_symlink() and p.stat().st_size < 200_000_000] if cache.is_dir() else []
    return [p for p in files if mentions(p.read_bytes().decode("latin-1"), model_id, key)]


def log_lines(model_id: str, key: str) -> dict[Path, int]:
    """Rerun's logs in BENCH_ROOT name the recordings they loaded."""
    found = {}
    for path in (config.bench_root() / ".rerun").glob("*.log"):
        count = sum(1 for line in path.read_text(errors="replace").splitlines() if mentions(line, model_id, key))
        if count:
            found[path] = count
    return found


def flops_entry(model_id: str) -> bool:
    table = config.CODE_ROOT / "flops.json"
    return table.exists() and model_id in json.loads(table.read_text()).get("glimpse_models", {})


def host_script(root: str, model_id: str, rec: dict | None, recorded: list[str], go: bool) -> str:
    """One shell script per cluster, run in its bench folder. It prints `job <id> <name> <state>` for each of the model's queued or
    running jobs, `waits <id> <dependency>` for other jobs with a dependency, `path <path>` for each of the model's files and `flops
    <file>` for FLOPs records naming it; with go it cancels the jobs, waits until they are gone, then deletes the files."""
    others = [r for r in record.all_records() if r["model_id"] != model_id]
    source = (rec or {}).get("source", "")
    paths = [f"results/{model_id}", f"tools/records/{model_id}.json"]
    folder = source.split(":", 1)[1].rstrip("/") if ":" in source else ""
    if folder and Path(folder).name and not any(r.get("source", "").rstrip("/").endswith(f"/{Path(folder).name}") for r in others):
        paths.append(f"models/{Path(folder).name}")     # the second cluster's copy of the folder the model was added from
    if (rec or {}).get("wrapper"):
        paths.append(rec["wrapper"])       # a reference model's contract wrapper, copied by bench run
    quoted = " ".join(shlex.quote(p) for p in paths)
    other_ids = " ".join(shlex.quote(r["model_id"]) for r in others)
    return f"""set -u
shopt -s nullglob
cd {shlex.quote(root)} 2>/dev/null || exit 0
M={shlex.quote(model_id)}
TAG={shlex.quote('_' + dispatch.script_tag(model_id) + '.sbatch')}
others=({other_ids})
recorded=" {' '.join(recorded)} "
live=""
for j in $(squeue -u "$USER" -h -o %i 2>/dev/null); do
  case "$recorded" in *" $j "*) live="$live $j"; continue;; esac
  if scontrol show job "$j" 2>/dev/null | grep -qF -e "$M" -e "$TAG"; then live="$live $j"; fi
done
for j in $live; do echo "job $j $(squeue -h -j "$j" -o '%j %T' 2>/dev/null)"; done
squeue -u "$USER" -h -o '%i %E' 2>/dev/null | while read -r j dependency; do
  case " $live " in *" $j "*) ;; *) [ "$dependency" != "(null)" ] && echo "waits $j $dependency";; esac
done
if [ {int(go)} = 1 ] && [ -n "$live" ]; then
  scancel $live
  for attempt in $(seq 1 {WAIT_SECONDS // 5}); do
    left=""
    for j in $live; do squeue -h -j "$j" -o %i 2>/dev/null | grep -q . && left="$left $j"; done
    [ -z "$left" ] && break
    sleep 5
  done
  if [ -n "$left" ]; then echo "stuck$left"; exit 4; fi
  echo "cancelled$live"
fi
# A file naming the model goes; one that names another model too (a script run for several, such as the FLOPs job's) loses only
# the lines naming it.
targets=()
edits=()
shared() {{ for o in ${{others[@]+"${{others[@]}}"}}; do grep -qF -- "$o" "$1" && return 0; done; return 1; }}
consider() {{ if shared "$1"; then edits+=("$1"); else targets+=("$1"); fi; }}
for p in {quoted}; do [ -e "$p" ] && targets+=("$p"); done
for f in jobs/*; do
  case "$f" in *"$TAG") targets+=("$f"); continue;; esac
  grep -qF -- "$M" "$f" 2>/dev/null && consider "$f"
done
ids=" $recorded $live "
for f in logs/*; do
  number=${{f##*_}}; number=${{number%.out}}
  case "$ids" in *" $number "*) targets+=("$f"); continue;; esac
  grep -qF -- "$M" "$f" 2>/dev/null && consider "$f"
done
for f in code/*/core code/*/core.[0-9]*; do      # a crashed job's memory, left in the code folder it ran in
  grep -qaF -- "$M" "$f" 2>/dev/null && consider "$f"
done
for p in ${{targets[@]+"${{targets[@]}}"}}; do echo "path $p"; done
for p in ${{edits[@]+"${{edits[@]}}"}}; do echo "lines $p"; done
python3 - "$M" {int(go)} <<'PY'
import glob, json, sys
model, go = sys.argv[1], sys.argv[2] == "1"
for path in sorted(glob.glob("results/flops/*.json")):
    with open(path) as handle:
        data = json.load(handle)
    entries = data.get("glimpse_models")
    if isinstance(entries, list) and any(isinstance(e, dict) and e.get("model_id") == model for e in entries):
        print("flops", path)
        if go:
            data["glimpse_models"] = [e for e in entries if not (isinstance(e, dict) and e.get("model_id") == model)]
            with open(path, "w") as handle:
                json.dump(data, handle, indent=1)
PY
if [ {int(go)} = 1 ]; then
  [ ${{#targets[@]}} -gt 0 ] && rm -rf -- "${{targets[@]}}"
  for p in ${{edits[@]+"${{edits[@]}}"}}; do {{ grep -vF -- "$M" "$p" || true; }} > "$p.removing.$$" && cat "$p.removing.$$" > "$p" && rm -f "$p.removing.$$"; done
fi
# Anything else in the bench folder still naming the model (the datasets and environments are not searched): listed, not touched.
covered() {{ for t in ${{targets[@]+"${{targets[@]}}"}} ${{edits[@]+"${{edits[@]}}"}}; do case "$1" in "$t"|"$t"/*) return 0;; esac; done; return 1; }}
grep -rlF --include='*.json' --include='*.sbatch' --include='*.out' --include='*.txt' --include='*.log' --include='*.csv' --include='*.py' -- "$M" \\
    results jobs logs tools heads models reference *.sbatch *.out *.py 2>/dev/null | while read -r f; do
  case "$f" in results/flops/*) continue;; esac
  [ {int(go)} = 0 ] && covered "$f" && continue
  echo "mention $f"
done
exit 0
"""


def on_host(host: str, model_id: str, rec: dict | None, recorded: list[str], go: bool) -> dict:
    script = host_script(cluster_hosts()[host], model_id, rec, recorded, go)
    # Safe to send again if the connection drops: cancelling and deleting twice changes nothing.
    reply = dispatch.remote(["bash", "-s"], input=script, text=True, check=False, host=host)
    found = {"jobs": [], "waits": [], "paths": [], "lines": [], "flops": [], "mention": [], "cancelled": [], "stuck": [], "error": ""}
    for line in reply.stdout.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "job":
            found["jobs"].append(rest)
        elif kind == "waits":
            found["waits"].append(rest)
        elif kind == "path":
            found["paths"].append(rest)
        elif kind in ("flops", "lines", "mention"):
            found[kind].append(rest)
        elif kind in ("cancelled", "stuck"):
            found[kind] = rest.split()
    if reply.returncode:
        found["error"] = (reply.stderr or "").strip()[-500:] or f"exit {reply.returncode}"
    return found


def summary(paths: list[str]) -> str:
    """Paths grouped by their first folder: `logs: 72 files (bench_ade_<job>.out, ...)`."""
    groups: dict[str, list[str]] = {}
    for path in paths:
        head, _, rest = path.partition("/")
        groups.setdefault(head, []).append(rest or head)
    return "; ".join(f"{head}/: {len(items)} ({', '.join(items[:2])}{', ...' if len(items) > 2 else ''})" if len(items) > 1 else f"{head}/{items[0]}" if items[0] != head else head
                     for head, items in groups.items())


def report_host(host: str, found: dict) -> None:
    print(f"  {host} ({cluster_hosts()[host]}):")
    if not (found["jobs"] or found["paths"] or found["lines"] or found["flops"]):
        print("    nothing")
    for job in found["jobs"]:
        print(f"    job {job}: cancelled")
    if found["paths"]:
        print(f"    deleted: {summary(found['paths'])}")
    if found["lines"]:
        print(f"    lines naming it taken out of: {summary(found['lines'])}")
    for path in found["flops"]:
        print(f"    {path}: its FLOPs entry taken out")


CODE_TEXT = TEXT + (".py", ".js", ".html", ".css", ".toml")
SKIPPED = {".venv", "__pycache__", ".git", ".pytest_cache", "node_modules"}


def code_places() -> list[tuple[Path, Path]]:
    """The code folder: nothing in it may name a particular model, so a mention found there after a removal is
    reported as left."""
    return [(config.CODE_ROOT, p) for p in config.CODE_ROOT.rglob("*")
            if p.is_file() and p.suffix in CODE_TEXT and not SKIPPED & set(p.relative_to(config.CODE_ROOT).parts)]


def leftovers_here(model_id: str, key: str, reference: bool = False) -> tuple[list[Path], int]:
    """Anything under BENCH_ROOT, or in the code folder still naming the model; and how many audit files do (audit
    reports describe what the system held on their date and are kept). A reference model is part of the code: only BENCH_ROOT counts."""
    left, audit = [], 0
    root = config.bench_root()
    places = [(root, p) for p in root.rglob("*")] + ([] if reference else code_places())
    for base, path in places:
        relative = path.relative_to(base).parts
        if relative[:2] == (".rerun", "data"):
            continue
        named = model_id in path.name or names_model(path.name, key)
        cached = relative[:2] == (".rerun", "cache")
        if not named and (path.suffix in CODE_TEXT or cached) and path.is_file() and path.stat().st_size < (200_000_000 if cached else 20_000_000):
            named = mentions(path.read_bytes().decode("latin-1"), model_id, key)
        if not named:
            continue
        if (relative[:1] == ("archive",) and len(relative) > 1 and relative[1].startswith("audit_")) or (base == config.CODE_ROOT and relative[:1] == ("audit",)):
            audit += 1
        else:
            left.append(path)
    return outermost(left), audit


def remove(model_id: str, go: bool) -> int:
    path = config.models_dir() / model_id / "model.json"
    rec = json.loads(path.read_text()) if path.exists() else record.REFERENCES.get(model_id)
    key = model_key(model_id, rec)
    jobs = job_records(model_id)
    hosts = cluster_hosts()
    recorded = {host: [str(job["job_id"]) for job in jobs if job.get("host", config.CLUSTER_HOST) == host] for host in hosts}
    here = local_files(model_id, key)
    logs = log_lines(model_id, key)
    reachable = {host: dispatch.can_reach(host) for host in hosts}
    if go and not all(reachable.values()):
        missing = [host for host, ok in reachable.items() if not ok]
        raise SystemExit(f"{', '.join(missing)} does not answer ({'; '.join(auth(h) for h in missing)}). Nothing was removed: a job left running "
                         "would write results after the model's files are gone.")
    there = {host: on_host(host, model_id, rec, recorded[host], go=False) for host in hosts if reachable[host]}
    if not (here or logs or flops_entry(model_id) or any(f["jobs"] or f["paths"] or f["lines"] or f["flops"] or f["mention"] for f in there.values())):
        raise SystemExit(f"no such model: {model_id}. See bench status.")
    print(f"{model_id}{'' if rec else ' (no record left; removing what remains)'}")
    if rec and rec.get("role") == "reference":
        print("  a reference model: bench run brings its record back (record.REFERENCES)")
    for host in hosts:
        if not reachable[host]:
            print(f"  {host}: does not answer ({auth(host)}); its jobs and files could not be listed")
            continue
        found = there[host]
        print(f"  {host} ({cluster_hosts()[host]}):")
        print(f"    jobs to cancel: {', '.join(found['jobs']) or 'none'}")
        print(f"    files to delete: {summary(found['paths']) if found['paths'] else 'none'}")
        if found["lines"]:
            print(f"    files that also name other models, to lose only the lines naming it: {summary(found['lines'])}")
        for flops_file in found["flops"]:
            print(f"    {flops_file}: its FLOPs entry to take out")
        if found["mention"]:
            print(f"    elsewhere, named but not removed (see for yourself): {summary(found['mention'])}")
        live = {job.split()[0] for job in found["jobs"]}
        waiting = [w for w in found["waits"] if any(re.search(rf"\b{j}\b", w) for j in live)]
        for line in waiting:
            print(f"    note: job {line.split()[0]} of another model waits on one of these ({line.split(' ', 1)[1]}) and will never start")
    print(f"  here ({config.bench_root()}):")
    print(f"    files to delete: {summary([str(local.relative_to(config.bench_root())) for local in here]) if here else 'none'}")
    for log, count in logs.items():
        print(f"    {log.relative_to(config.bench_root())}: {count} line(s) naming it")
    if flops_entry(model_id):
        print(f"    {config.CODE_ROOT / 'flops.json'}: its entry")
    if not go:
        print("nothing removed: add --go to remove all of the above")
        return 0
    print("removing")
    for host in hosts:
        done = on_host(host, model_id, rec, recorded[host], go=True)
        if done["stuck"] or done["error"]:
            raise SystemExit(f"{host}: {'jobs ' + ' '.join(done['stuck']) + ' did not stop' if done['stuck'] else done['error']}. "
                             "Nothing here was removed; run bench remove again.")
        report_host(host, done)
    for local in here:
        if local.is_dir() and not local.is_symlink():
            shutil.rmtree(local)
        else:
            local.unlink()
    for log in logs:
        log.write_text("".join(line for line in log.read_text(errors="replace").splitlines(keepends=True) if not mentions(line, model_id, key)))
    table = config.CODE_ROOT / "flops.json"
    had_flops = flops_entry(model_id)
    if had_flops:
        data = json.loads(table.read_text())
        del data["glimpse_models"][model_id]
        table.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"  here: deleted {len(here)} path(s)" + (f", {sum(logs.values())} Rerun log line(s)" if logs else "") + (", its flops.json entry" if had_flops else ""))
    from . import site

    site.build()
    print("  pages built again without it")
    left, audit = leftovers_here(model_id, key, reference=bool(rec and rec.get("role") == "reference") or model_id in record.REFERENCES)
    again = {host: on_host(host, model_id, rec, [], go=False) for host in hosts}
    remaining = [f"{host}: {item}" for host, found in again.items() for item in found["jobs"] + found["paths"] + found["lines"] + found["flops"] + found["mention"]]
    remaining += [str(path) for path in left]
    if remaining:
        print("still naming the model:")
        for item in remaining:
            print(f"  {item}")
    else:
        print(f"nothing of {model_id} is left in the benchmark system")
    if audit:
        print(f"  ({audit} file(s) of past audits name it and are kept: they record what the system held then)")
    if rec and rec.get("source"):
        print(f"  the folder it was added from is not the benchmark's and is kept: {rec['source']}")
    return 1 if remaining else 0
