"""bench remove, against two fake clusters: the script each cluster gets runs here, with squeue, scontrol and scancel replaced by stubs
that read and change a queue file. Nothing reaches a network or a real Slurm."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

from bench import config, dispatch, removal, site

A, B = "a@1~aaaa1111", "b@1~bbbb2222"       # A is removed, B stays
RECORDS = {A: {"model_id": A, "model_key": "a_1", "name": "a", "step": 1, "source": "cluster:/projects/x/submissions/a"},
           B: {"model_id": B, "model_key": "b_1", "name": "b", "step": 1, "source": "cluster:/projects/x/submissions/b"}}

SQUEUE = """#!/usr/bin/env python3
import os, sys
rows = [line.split("|") for line in open(os.environ["FAKE_QUEUE"]).read().splitlines() if line]
args = sys.argv[1:]
if "-j" in args:
    rows = [row for row in rows if row[0] == args[args.index("-j") + 1]]
form = args[args.index("-o") + 1]
for job, name, state, dependency, text in rows:
    print(form.replace("%i", job).replace("%j", name).replace("%T", state).replace("%E", dependency))
"""
SCONTROL = """#!/usr/bin/env python3
import os, sys
for job, name, state, dependency, text in (line.split("|") for line in open(os.environ["FAKE_QUEUE"]).read().splitlines() if line):
    if job == sys.argv[3]:
        print(f"JobId={job} JobName={name} {text}")
"""
SCANCEL = """#!/usr/bin/env python3
import os, sys
path = os.environ["FAKE_QUEUE"]
rows = [line for line in open(path).read().splitlines() if line and line.split("|")[0] not in sys.argv[1:]]
open(path, "w").write("".join(row + "\\n" for row in rows))
open(path + ".cancelled", "a").write(" ".join(sys.argv[1:]) + "\\n")
"""


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    bench, code, cluster, cluster2, stubs = (tmp_path / name for name in ("bench", "code", "cluster", "cluster2", "bin"))
    monkeypatch.setenv("BENCH_ROOT", str(bench))
    monkeypatch.setattr(config, "CODE_ROOT", code)
    for name, value in (("CLUSTER_HOST", "cluster"), ("CLUSTER_ROOT", str(cluster)), ("CLUSTER2_HOST", "cluster2"), ("CLUSTER2_ROOT", str(cluster2))):
        monkeypatch.setattr(config, name, value)
    for model, rec in RECORDS.items():
        write(bench / "models" / model / "model.json", json.dumps(rec))
        write(bench / "results" / model / "ade_square" / "R-IID_v0" / "result.json", json.dumps({"value": 1.0}))
    write(bench / "results" / A / "davis" / "shared" / "bear.npz")      # A's clips: every davis viewer file may come from them
    write(bench / "archive" / A / "old" / "result.json")
    write(bench / "jobs" / "101.json", json.dumps({"job_id": "101", "model_id": A, "task": "davis", "state": "submitted"}))
    write(bench / "jobs" / "100.json", json.dumps({"job_id": "100", "model_id": A, "task": "nyu", "state": "collected"}))
    write(bench / "jobs" / "201.json", json.dumps({"job_id": "201", "model_id": B, "task": "davis", "state": "submitted"}))
    write(bench / "work" / "small_nyu_100" / "result.json")
    write(bench / "work" / "small_nyu_201" / "result.json")
    for task in ("davis", "ade_square"):
        for key in ("a_1", "b_1"):
            write(bench / "viewer" / task / "layers" / f"{key}__R_IID_v0" / "s.rrd")
            write(bench / "viewer" / task / "panel" / f"{key}__R_IID_v0" / "s.json")
            write(bench / "site" / "layouts" / task / f"{key}__R_IID_v0.rbl")
        write(bench / "site" / "layouts" / task / "b_1__R_IID_v0__and__a_1__C2F_v0.rbl")
        write(bench / "viewer" / task / "base" / "s.rrd")
    write(bench / ".rerun" / "catalog.log", "Loading viewer/davis/layers/a_1__R_IID_v0/s.rrd\nLoading viewer/davis/layers/b_1__R_IID_v0/s.rrd\n"
                                            'Loading "viewer/sa/layers/a_1/2.rrd"\nLoading "viewer/sa/layers/a_10/2.rrd"\n')
    write(bench / ".rerun" / "cache" / "mozilla" / "entries" / "AA", "\x00{\"model_key\": \"a_1\"}\x00")       # a browser's cache of a page
    write(bench / ".rerun" / "cache" / "mozilla" / "entries" / "BB", "\x00{\"model_key\": \"b_1\"}\x00")
    write(code / "README.md", f"Nothing here may name a model, yet this names {A}.\n")      # reported as left, never edited
    write(code / "flops.json", json.dumps({"glimpse_models": {A: {"per_look": 1.0}, B: {"per_look": 2.0}}}))

    tag_a, tag_b = dispatch.script_tag(A), dispatch.script_tag(B)
    for model, tag, job in ((A, tag_a, "101"), (B, tag_b, "201")):
        write(cluster / "results" / model / "davis_full" / "result.json")
        write(cluster / "jobs" / f"davis_c0de_{tag}.sbatch")
        write(cluster / "logs" / f"bench_davis_{job}.out")
        write(cluster / "tools" / "records" / f"{model}.json")
    write(cluster / "logs" / "bench_flops_99.out", f"record {A}\n")      # a job no record knows, whose log names A
    write(cluster / "jobs" / "davis_c0de.sbatch", f"--record results/{A}/davis_full.model.json\n")       # before the mark in the name
    write(cluster / "jobs" / "flops.sbatch", f"measure {A}\nmeasure {B}\n")        # run for both: only A's line goes
    write(cluster / "results" / "canvit_paper_ade" / "note.txt", f"compared with {A}\n")     # elsewhere: listed, not touched
    write(cluster / "code" / "c0de" / "core", f"\x00\x01{A}/ssv2_full\x00")        # a crashed job of A's left its memory here
    write(cluster / "code" / "c0de" / "bench" / "job" / "run.py", "code")
    write(cluster / "results" / "flops" / "models_0.json", json.dumps({"glimpse_models": [{"model_id": A}, {"model_id": B}], "dinov3_b": {}}))
    write(cluster / "queue", f"101|bench_davis|RUNNING|(null)|Command=/r/jobs/davis_c0de_{tag_a}.sbatch\n"
                              f"102|bench_davis|PENDING|afterany:101(unfulfilled)|Command=/r/jobs/davis_c0de_{tag_a}.sbatch\n"
                              f"201|bench_davis|PENDING|afterok:101(unfulfilled)|Command=/r/jobs/davis_c0de_{tag_b}.sbatch\n")
    for model, folder in ((A, "a"), (B, "b")):
        write(cluster2 / "results" / model / "ssv2_own_full.model.json")
        write(cluster2 / "models" / folder / "meta.json")
    write(cluster2 / "queue", f"301|bench_ssv2_own_uiid|PENDING|(null)|Command=/h/x.sbatch Environment=MODEL={A},FOLDER=a\n"
                         f"302|bench_ssv2_own_uiid|PENDING|(null)|Command=/h/x.sbatch Environment=MODEL={B},FOLDER=b\n")
    for name, text in (("squeue", SQUEUE), ("scontrol", SCONTROL), ("scancel", SCANCEL)):
        write(stubs / name, text).chmod(0o755)

    hosts = {"cluster": cluster, "cluster2": cluster2}
    monkeypatch.setattr(removal, "HOSTS", {host: str(root) for host, root in hosts.items()})
    reach = {host: True for host in hosts}
    monkeypatch.setattr(dispatch, "can_reach", lambda host="cluster": reach[host])

    def on_cluster(command, *, input=None, text=False, check=True, repeatable=True, tries=5, host="cluster"):
        assert command == ["bash", "-s"]
        env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "FAKE_QUEUE": str(hosts[host] / "queue"), "USER": "me"}
        return subprocess.run(command, input=input, capture_output=True, text=text, env=env)

    monkeypatch.setattr(dispatch, "remote", on_cluster)
    built = []
    monkeypatch.setattr(site, "build", lambda: built.append(True))
    return {"bench": bench, "code": code, "cluster": cluster, "cluster2": cluster2, "reach": reach, "built": built}


def queue(root: Path) -> list[str]:
    return [line.split("|")[0] for line in (root / "queue").read_text().splitlines() if line]


def test_names():
    assert removal.model_key("run_x@19500~0123abcd", None) == "run_x_19500"
    assert removal.names_model("a_1__R_IID_K4_v0_keep", "a_1") and removal.names_model("b_1__R_v0__and__a_1__C2F_v0.rbl", "a_1")
    assert not removal.names_model("a_10__R_v0", "a_1") and not removal.names_model("b_1__R_v0", "a_1")
    assert removal.names_model("a_1", "a_1") and removal.mentions('"viewer/x/layers/a_1/2.rrd"', "a@1~f", "a_1")
    assert not removal.mentions("layers/a_10/2.rrd layers/a_1_b__R_v0", "a@1~f", "a_1")


def test_dry_run_lists_and_touches_nothing(world, capsys):
    before = sorted(p for p in world["bench"].rglob("*"))
    assert removal.remove(A, go=False) == 0
    out = capsys.readouterr().out
    assert "101 bench_davis RUNNING" in out and "102 bench_davis PENDING" in out and "301 bench_ssv2_own_uiid PENDING" in out
    assert "201" not in out.split("jobs to cancel:")[1].split("\n")[0]
    assert "job 201 of another model waits on one of these" in out
    assert "results/flops/models_0.json: its FLOPs entry to take out" in out and "nothing removed" in out
    assert "to lose only the lines naming it: jobs/flops.sbatch" in out and "davis_c0de.sbatch" in out
    assert "named but not removed (see for yourself): results/canvit_paper_ade/note.txt" in out
    assert sorted(p for p in world["bench"].rglob("*")) == before
    assert queue(world["cluster"]) == ["101", "102", "201"] and queue(world["cluster2"]) == ["301", "302"]
    assert not world["built"]


def test_remove_takes_every_trace_and_nothing_else(world, capsys):
    bench, cluster, cluster2 = world["bench"], world["cluster"], world["cluster2"]
    assert removal.remove(A, go=True) == 1         # the stray mention is left, and said
    out = capsys.readouterr().out
    assert "still naming the model:" in out and f"nothing of {A} is left" not in out
    # jobs: A's cancelled on both clusters (the recorded one, its chain, the second cluster's), B's left
    assert queue(cluster) == ["201"] and queue(cluster2) == ["302"]
    assert (cluster / "queue.cancelled").read_text().split() == ["101", "102"] and (cluster2 / "queue.cancelled").read_text().split() == ["301"]
    # the clusters
    assert not (cluster / "results" / A).exists() and (cluster / "results" / B).exists()
    assert sorted(p.name for p in (cluster / "jobs").iterdir()) == [f"davis_c0de_{dispatch.script_tag(B)}.sbatch", "flops.sbatch"]
    assert (cluster / "jobs" / "flops.sbatch").read_text() == f"measure {B}\n"
    assert (cluster / "results" / "canvit_paper_ade" / "note.txt").exists()
    assert not (cluster / "code" / "c0de" / "core").exists() and (cluster / "code" / "c0de" / "bench" / "job" / "run.py").exists()
    assert "cluster: results/canvit_paper_ade/note.txt" in out
    assert str(world["code"] / "README.md") in out.split("still naming the model:")[1] and A in (world["code"] / "README.md").read_text()
    assert sorted(p.name for p in (cluster / "logs").iterdir()) == ["bench_davis_201.out"]
    assert sorted(p.name for p in (cluster / "tools" / "records").iterdir()) == [f"{B}.json"]
    assert json.loads((cluster / "results" / "flops" / "models_0.json").read_text())["glimpse_models"] == [{"model_id": B}]
    assert not (cluster2 / "results" / A).exists() and not (cluster2 / "models" / "a").exists()
    assert (cluster2 / "results" / B).exists() and (cluster2 / "models" / "b").exists()
    # here
    for gone in (bench / "models" / A, bench / "results" / A, bench / "archive" / A, bench / "jobs" / "101.json", bench / "jobs" / "100.json",
                 bench / "work" / "small_nyu_100", bench / "viewer" / "ade_square" / "layers" / "a_1__R_IID_v0",
                 bench / "viewer" / "ade_square" / "panel" / "a_1__R_IID_v0", bench / "site" / "layouts" / "davis" / "a_1__R_IID_v0.rbl",
                 bench / "site" / "layouts" / "davis" / "b_1__R_IID_v0__and__a_1__C2F_v0.rbl"):
        assert not gone.exists(), gone
    # DAVIS files may have been drawn from A's clips: all of them go, to be drawn again from B's
    assert not any((bench / "viewer" / "davis" / kind).exists() for kind in ("base", "layers", "panel"))
    for kept in (bench / "models" / B, bench / "results" / B, bench / "jobs" / "201.json", bench / "work" / "small_nyu_201",
                 bench / "viewer" / "ade_square" / "layers" / "b_1__R_IID_v0", bench / "viewer" / "ade_square" / "base" / "s.rrd",
                 bench / "site" / "layouts" / "davis" / "b_1__R_IID_v0.rbl"):
        assert kept.exists(), kept
    assert not (bench / ".rerun" / "cache" / "mozilla" / "entries" / "AA").exists() and (bench / ".rerun" / "cache" / "mozilla" / "entries" / "BB").exists()
    assert (bench / ".rerun" / "catalog.log").read_text() == 'Loading viewer/davis/layers/b_1__R_IID_v0/s.rrd\nLoading "viewer/sa/layers/a_10/2.rrd"\n'
    assert list(json.loads((world["code"] / "flops.json").read_text())["glimpse_models"]) == [B]
    assert world["built"] == [True]
    assert removal.remove(A, go=False) == 0        # a second look finds only the mention left on purpose
    out = capsys.readouterr().out
    assert "jobs to cancel: none" in out and "files to delete: none" in out and "see for yourself): results/canvit_paper_ade/note.txt" in out
    (cluster / "results" / "canvit_paper_ade" / "note.txt").unlink()
    with pytest.raises(SystemExit, match="no such model"):       # and once that is gone, nothing
        removal.remove(A, go=True)


def test_a_silent_cluster_stops_it_before_anything_goes(world):
    world["reach"][config.CLUSTER2_HOST] = False
    with pytest.raises(SystemExit, match="cluster2 does not answer"):
        removal.remove(A, go=True)
    assert (world["bench"] / "models" / A).exists() and queue(world["cluster"]) == ["101", "102", "201"]


def test_the_fields_given_with_a_model_live_with_its_record(tmp_path, monkeypatch):
    """Bench add keeps the fields file beside the record, not in the code folder, so a removal takes it too."""
    from bench import ingest, record, validate

    monkeypatch.setenv("BENCH_ROOT", str(tmp_path / "bench"))
    fields = write(tmp_path / "anywhere" / "m.json", json.dumps({"scene_px": 512}))
    monkeypatch.setattr(ingest, "fetch", lambda source: (tmp_path / "folder", False))
    monkeypatch.setattr(record, "build", lambda folder, source, given, description: {"model_id": "m@1~abcd1234", "route": "model", "params": 1, "not_reported": []})
    monkeypatch.setattr(ingest, "load_stats", lambda folder: None)
    monkeypatch.setattr(validate, "validate_export", lambda folder, rec, stats: ([], {}))
    monkeypatch.setattr(validate, "report", lambda checks: "")
    monkeypatch.setattr(validate, "checks_json", lambda checks: [])
    assert ingest.add("folder", str(fields), None) == 0
    assert (tmp_path / "bench" / "models" / "m@1~abcd1234" / "fields.json").read_text() == fields.read_text()
