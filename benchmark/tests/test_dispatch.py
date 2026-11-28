"""bench run and bench open's collection, without touching the cluster: nothing here may reach a network or start a job."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from bench import config, dispatch

MODEL = "m@1~abcdef12"
RECORD = {"model_id": MODEL, "name": "m", "step": 1, "model_key": "m_1", "source": "cluster:/projects/x/m",
          "train_episode": {"kind": "glances", "warmup_max": 8, "graded": 8, "stay": 0.3, "policy": "U-IID"}}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    """Stand-in values for $BENCH_ROOT/paths.json (PATHS.md): the code holds none."""
    monkeypatch.setattr(config, "CLUSTER_HOST", "cluster")
    monkeypatch.setattr(config, "CLUSTER_ROOT", "/cluster/bench")
    for key in config.CLUSTER:
        monkeypatch.setitem(config.CLUSTER, key, f"/cluster/{key}")
    for task in config.DATA:
        monkeypatch.setitem(config.DATA, task, f"/cluster/data/{task}")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    (tmp_path / "models" / MODEL).mkdir(parents=True)
    (tmp_path / "models" / MODEL / "model.json").write_text(json.dumps(RECORD))
    return tmp_path


@pytest.fixture
def no_remote(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError(f"this must not reach a process: {args}")

    monkeypatch.setattr(subprocess, "run", refuse)


def test_dry_run_prints_the_cost_and_starts_nothing(root, no_remote, capsys):
    assert dispatch.run(MODEL, ["davis", "ade"], "davis=2,ade=32", go=False) == 0
    out = capsys.readouterr().out
    assert "davis: 2 of 30 samples" in out and "ade_square: 32 of 2000 samples" in out and "NHR" in out
    assert "not submitted" in out


def test_small_run_arguments():
    plans = dispatch.plan(RECORD, ["davis", "ade"], {"davis": "2", "ade": "32"})
    davis, ade = (dispatch.job_script(RECORD, p, "/code", "/model", "/out") for p in plans)
    assert "--limit 2 --rows R-IID:1:0,R-IID:4:0,C2F:4:0" in davis and "--samples" not in davis
    assert "--limit 32 --rows C2F:0,R-IID:0" in ade
    named = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["davis"], {"davis": "dog+judo"})[0], "/code", "/model", "/out")
    assert "--samples dog,judo" in named


def test_full_run_has_no_limit_and_uses_the_real_environment():
    script = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["davis"], {})[0], "/code", "/model", "/out")
    assert "--limit" not in script and "--samples" not in script
    assert 'export PATH="/cluster/cluster_python:$PATH"' in script and 'export HF_HOME="/cluster/cluster_hf_home"' in script
    assert 'export DAVIS_ROOT="/cluster/data/davis"' in script and 'PYTHONPATH="/code:/cluster/cluster_dinov3:/cluster/cluster_davis_eval"' in script
    assert subprocess.run(["bash", "-n"], input=script.encode()).returncode == 0


def test_unbuilt_task_is_refused():
    with pytest.raises(SystemExit, match="not built yet"):
        dispatch.plan(RECORD, ["kinetics"], {})


def test_a_model_not_on_the_cluster_is_refused(root, no_remote):
    local = dict(RECORD, source="/some/local/folder")
    (root / "models" / MODEL / "model.json").write_text(json.dumps(local))
    with pytest.raises(SystemExit, match="must be on the cluster"):
        dispatch.run(MODEL, ["davis"], "", go=False)


def test_collect_with_no_jobs_touches_nothing(root, no_remote):
    dispatch.collect()


def test_collect_with_a_dead_certificate_only_warns(root, monkeypatch, capsys):
    (root / "jobs").mkdir()
    (root / "jobs" / "1.json").write_text(json.dumps({"job_id": "1", "model_id": MODEL, "task": "davis", "state": "submitted"}))
    monkeypatch.setattr(dispatch, "can_reach", lambda: False)
    dispatch.collect()
    assert "log in to the cluster again" in capsys.readouterr().out
    assert json.loads((root / "jobs" / "1.json").read_text())["state"] == "submitted"


def test_collected_jobs_are_not_checked_again(root, no_remote):
    (root / "jobs").mkdir()
    (root / "jobs" / "1.json").write_text(json.dumps({"job_id": "1", "model_id": MODEL, "task": "davis", "state": "collected"}))
    dispatch.collect()


def test_imagenet_scores_a_handed_over_models_cls_when_it_declares_one(root, no_remote, capsys):
    """A handed-over model's out["cls"] is scored through the teacher's classifier; a model without a CLS is left out."""
    with pytest.raises(SystemExit, match="nothing to run"):
        dispatch.run(MODEL, ["imagenet"], "", go=False)
    assert "the model declares no CLS" in capsys.readouterr().out
    (root / "models" / MODEL / "model.json").write_text(json.dumps({**RECORD, "has_cls": True}))
    assert dispatch.run(MODEL, ["imagenet", "davis"], "", go=False) == 0
    out = capsys.readouterr().out
    assert "imagenet: 50000 of 50000 samples" in out and "--task imagenet" in out and "--model-folder /projects/x/m" in out
    assert dispatch.plan({**RECORD, "has_cls": True}, ["imagenet"], {})[0]["gpu_hours"] == dispatch.MODEL_GPU_HOURS["imagenet"]


def test_imagenet_runs_the_released_model_alone(root, no_remote, capsys):
    assert dispatch.run("canvit_b_released", ["imagenet"], "imagenet=2000", go=False) == 0
    out = capsys.readouterr().out
    assert "imagenet: 2000 of 50000 samples" in out and "--limit 2000" in out and "--model-folder" not in out and "--rows" not in out


def test_a_small_segmentation_run_trains_a_short_probe():
    script = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ade"], {"ade": "32"})[0], "/code", "/model", "/out")
    assert "--probe-steps 200" in script
    full = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ade"], {})[0], "/code", "/model", "/out")
    assert "--probe-steps" not in full


def test_a_small_run_never_replaces_a_full_one(root, monkeypatch, capsys):
    final = root / "results" / MODEL / "ade" / "C2F_v0"
    final.mkdir(parents=True)
    (final / "result.json").write_text(json.dumps({"n_items": 2000, "n_expected": 2000}))
    fetched = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: (fetched.append(command[-1]), Path(command[-1]).mkdir(parents=True), subprocess.CompletedProcess(command, 0))[2])
    dispatch.fetch_results({"model_id": MODEL, "task": "ade", "job_id": "9", "out": "/out", "tag": "limit"})
    assert (final / "result.json").exists()
    assert (root / "work" / "small_ade_9").is_dir() and "kept in" in capsys.readouterr().out


def test_a_licensed_dataset_is_private_on_both_machines():
    script = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ssv2"], {"ssv2": "64"})[0], "/code", "/model", "/out")
    assert "umask 077" in script and "--probe-train-videos 6400" in script and "--rows R-IID:1:0,R-IID:4:0" in script
    assert "umask" not in dispatch.job_script(RECORD, dispatch.plan(RECORD, ["nyu"], {"nyu": "32"})[0], "/code", "/model", "/out")


def test_a_task_longer_than_the_job_limit_runs_as_a_chain():
    long = dict(dispatch.plan(RECORD, ["nyu"], {})[0], gpu_hours=30.0)
    assert dispatch.parts(long) == 3
    script = dispatch.job_script(RECORD, long, "/code", "/model", "/out")
    assert "--time=24:00:00" in script and "--skip-if-done" in script
    nyu = dispatch.plan(RECORD, ["nyu"], {})[0]
    assert dispatch.parts(nyu) == 1 and "--skip-if-done" not in dispatch.job_script(RECORD, nyu, "/code", "/model", "/out")


def test_a_timed_out_part_of_a_chain_is_not_an_error(root, monkeypatch, capsys):
    (root / "jobs").mkdir()
    (root / "jobs" / "5.json").write_text(json.dumps({"job_id": "5", "model_id": MODEL, "task": "ssv2", "state": "submitted", "part": 1, "parts": 3}))
    monkeypatch.setattr(dispatch, "can_reach", lambda: True)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="TIMEOUT\n", stderr=""))
    dispatch.collect()
    assert json.loads((root / "jobs" / "5.json").read_text())["state"] == "continued" and "continues" in capsys.readouterr().out


def test_action_recognition_takes_whole_nodes_and_the_shared_heads():
    full = dispatch.plan(RECORD, ["ssv2"], {})[0]
    script = dispatch.job_script(RECORD, full, "/code", "/model", "/out")
    assert "--gpus-per-node=4" in script and "--cpus-per-task=288" in script and "torchrun --standalone --nproc_per_node=4" in script
    assert f"BENCH_HEADS={dispatch.HEADS}" in script and dispatch.parts(full) == 1
    assert "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600" in script
    one = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["nyu"], {})[0], "/code", "/model", "/out")
    assert "--gpus-per-node=1" in one and "python -u -m bench.job.run" in one


def test_the_models_own_action_probe_runs_the_same_job_with_its_flag():
    full = dispatch.plan(RECORD, ["ssv2_own"], {})[0]
    script = dispatch.job_script(RECORD, full, "/code", "/model", "/out")
    assert "--job-name=bench_ssv2_own" in script and "--task ssv2 --own-probe" in script and "umask 077" in script and 'SSV2_ROOT="' in script and "--gpus-per-node=4" in script
    small = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ssv2_own"], {"ssv2_own": "64"})[0], "/code", "/model", "/out")
    assert "--own-probe --limit 64" in small and "--probe-train-videos 6400" in small
    assert dispatch.private("ssv2_own") and not dispatch.private("nyu")


def test_the_tracking_sets_without_a_public_answer_key_run_their_own_lists():
    script = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ytvos"], {})[0], "/code", "/model", "/out")
    assert 'YTVOS_ROOT="/cluster/data/ytvos"' in script and "--task ytvos" in script
    assert dispatch.plan(RECORD, ["mose"], {"mose": "2"})[0]["items"] == 2


def test_a_dropped_connection_is_tried_again_but_a_job_is_never_submitted_twice(monkeypatch):
    monkeypatch.setattr(dispatch.time, "sleep", lambda seconds: None)
    replies = iter([subprocess.CompletedProcess([], 255, b"", b"kex_exchange_identification: read: Connection reset by peer"), subprocess.CompletedProcess([], 0, b"", b"")])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: next(replies))
    assert dispatch.remote(["true"]).returncode == 0
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (calls.append(1), subprocess.CompletedProcess([], 255, "", "Connection to cluster closed."))[1])
    assert dispatch.remote(["sbatch", "x"], text=True, check=False, repeatable=False).returncode == 255 and len(calls) == 1


def test_ade_on_the_centre_square_runs_the_segmentation_job_with_its_flag():
    full = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ade_square"], {})[0], "/code", "/model", "/out")
    assert "--task ade --square" in full and "ADE20K_ROOT=" in full
    small = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ade_square"], {"ade_square": "32"})[0], "/code", "/model", "/out")
    assert "--square --limit 32" in small and f"--probe-steps {dispatch.SMALL_PROBE_STEPS}" in small


def test_ssv2_runs_across_nodes_with_one_torchrun_per_node():
    item = dispatch.plan(RECORD, ["ssv2_own"], {}, nodes=4)[0]
    script = dispatch.job_script(RECORD, item, "/code", "/model", "/out")
    assert item["nodes"] == 4 and "#SBATCH --nodes=4" in script and "#SBATCH --gpus-per-node=4" in script
    assert "srun --ntasks=4 --ntasks-per-node=1" in script and "torchrun --nnodes=4 --nproc_per_node=4 --rdzv_backend=c10d" in script
    assert 'NCCL_NET="AWS Libfabric"' in script and "--standalone" not in script
    single = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["ssv2"], {}, nodes=1, hours=1)[0], "/code", "/model", "/out")
    assert "torchrun --standalone --nproc_per_node=4" in single and "NCCL_NET" not in single and "#SBATCH --time=01:00:00" in single
    davis = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["davis"], {})[0], "/code", "/model", "/out")
    assert "#SBATCH --nodes=1" in davis and "python -u -m bench.job.run" in davis


def test_ssv2_refuses_rank_counts_that_do_not_divide_its_batch():
    with pytest.raises(SystemExit):
        dispatch.plan(RECORD, ["ssv2"], {}, nodes=3)


def test_a_model_without_flops_gets_the_flops_task_with_its_first_run(root, capsys):
    """FLOPs are part of the protocol: bench run adds the measurement for a model that has none."""
    dispatch.run(MODEL, ["davis"], "", go=False)
    out = capsys.readouterr().out
    assert "the flops task is added" in out and "--task flops" in out and "DAVIS_ROOT" in out
    script = dispatch.job_script(RECORD, dispatch.plan(RECORD, ["flops"], {})[0], "/code", "/model", "/out")
    assert "--task flops" in script and "_ROOT=" not in script


def test_a_run_sends_every_family_but_ssv2_on_the_centre_square_by_default():
    """By default every task but SSv2, and of the tasks with two views only our preferable (the centre square)."""
    tasks, notes = dispatch.select([])
    assert tasks == ["davis", "ytvos", "mose", "ade_square", "imagenet", "nyu", "tapvid", "navi_square", "spair_square"]
    assert any("SSv2 is left out" in n for n in notes)


def test_a_run_can_be_cut_by_kind_view_and_family():
    assert dispatch.select([], kind="video")[0] == ["davis", "ytvos", "mose", "tapvid"]
    assert dispatch.select([], kind="still")[0] == ["ade_square", "imagenet", "nyu", "navi_square", "spair_square"]
    assert dispatch.select(["navi", "tapvid"], their=True)[0] == ["navi_square", "navi", "tapvid", "tapvid_whole"]
    tasks, notes = dispatch.select(["ade", "nyu", "davis"], our=False, their=True)
    assert tasks == ["ade", "nyu_whole", "davis_whole"] and not notes
    assert dispatch.select(["ssv2"], their=True)[0] == ["ssv2", "ssv2_own", "ssv2_whole", "ssv2_own_whole"]
    assert "ssv2" in dispatch.select(["all"])[0]
    assert dispatch.select([], jobs=["ssv2"])[0] == ["ssv2"]          # one job by its name: the teacher probe alone
    assert dispatch.select(["imagenet"])[0] == ["imagenet"]
    with pytest.raises(SystemExit, match="--jobs ade_square"):
        dispatch.select(["ade_square"])
    with pytest.raises(SystemExit, match="no view"):
        dispatch.select(["davis"], our=False)


def test_a_familys_limit_holds_for_each_of_its_views():
    plans = dispatch.plan(RECORD, ["ade_square", "ade"], {"ade": "32"})
    assert [p["items"] for p in plans] == [32, 32]


def test_whole_image_ssv2_trains_its_own_probes_and_waits_for_nothing(root, monkeypatch, capsys):
    """The squashed whole frame gets probes trained on squashed crops, so its jobs no longer wait for the square ones.
    A full run whose teacher probe is not kept plans its training."""
    submitted = []

    def fake_remote(command, **kwargs):
        if command[0] == "sbatch":
            submitted.append(command)
            return subprocess.CompletedProcess(command, 0, f"{100 + len(submitted)}\n", "")
        if command[0] == "test":       # no teacher probe kept yet
            return subprocess.CompletedProcess(command, 1, "", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(dispatch, "remote", fake_remote)
    monkeypatch.setattr(dispatch, "copy", lambda *a, **k: None)
    monkeypatch.setattr(dispatch, "can_reach", lambda: True)
    (root / "results" / MODEL / "flops").mkdir(parents=True)
    (root / "results" / MODEL / "flops" / "flops.json").write_text("{}")
    dispatch.run(MODEL, ["ssv2"], "ssv2=64", go=True, their=True)
    assert len(submitted) == 4 and not any(part.startswith("--dependency") for command in submitted for part in command)
    capsys.readouterr()
    dispatch.run(MODEL, ["ssv2"], "", go=True, their=True)
    out = capsys.readouterr().out
    assert out.count("trains it first") == 2 and f"about {dispatch.GPU_HOURS['ssv2'] + dispatch.TEACHER_PROBE_HOURS:.2f} GPU-hours" in out


def test_a_run_of_chosen_rows_joins_the_full_results(root, monkeypatch, capsys):
    """U-IID rows are added to a task's results without replacing the rows already there."""
    final = root / "results" / MODEL / "davis"
    for name in ("R-IID_K1_v0_keep", "shared"):
        (final / name).mkdir(parents=True)
    (final / "R-IID_K1_v0_keep" / "result.json").write_text("{}")

    def fake_copy(arguments, tries=5):
        stage = Path(arguments[-1])
        (stage / "U-IID_K1_v0_keep").mkdir(parents=True)
        (stage / "U-IID_K1_v0_keep" / "result.json").write_text("{}")
        (stage / "shared").mkdir()

    monkeypatch.setattr(dispatch, "copy", fake_copy)
    dispatch.fetch_results({"model_id": MODEL, "task": "davis", "job_id": "9", "out": "/out", "tag": "rows", "rows": "U-IID:1:0"})
    assert sorted(p.name for p in final.iterdir()) == ["R-IID_K1_v0_keep", "U-IID_K1_v0_keep", "shared"]
    assert not any(p.name.startswith(".davis") for p in final.parent.iterdir())


def test_rows_runs_write_to_their_own_folder_on_the_cluster(root, capsys):
    dispatch.run(MODEL, [], "", go=False, jobs=["davis"], rows="U-IID:1:0")
    assert "davis_rows_" in capsys.readouterr().out


def test_a_full_run_collected_after_a_rows_run_keeps_its_rows(root, monkeypatch, capsys):
    """Rows merged by a rows run (U-IID) survive a later full run of the task, so a rows run need not wait for it."""
    final = root / "results" / MODEL / "ytvos_whole"
    (final / "R-IID_K1_v0_keep").mkdir(parents=True)
    (final / "R-IID_K1_v0_keep" / "result.json").write_text('{"old": true}')
    (final / "U-IID_K1_v0_keep").mkdir()
    (final / "U-IID_K1_v0_keep" / "result.json").write_text("{}")
    (final / "U-IID_K1_v0_keep" / dispatch.ROWS_MARK).write_text("")

    def fake_copy(arguments, tries=5):
        stage = Path(arguments[-1])
        (stage / "R-IID_K1_v0_keep").mkdir(parents=True)
        (stage / "R-IID_K1_v0_keep" / "result.json").write_text('{"new": true}')

    monkeypatch.setattr(dispatch, "copy", fake_copy)
    dispatch.fetch_results({"model_id": MODEL, "task": "ytvos_whole", "job_id": "7", "out": "/out", "tag": "full"})
    assert sorted(p.name for p in final.iterdir()) == ["R-IID_K1_v0_keep", "U-IID_K1_v0_keep"]
    collected = json.loads((final / "R-IID_K1_v0_keep" / "result.json").read_text())
    assert collected["new"] is True and collected["job_id"] == "7" and "old" not in collected      # each result names the job that made it


def test_a_job_submitted_before_a_full_rerun_of_its_task_is_not_collected():
    old = {"job_id": "1", "model_id": MODEL, "task": "ytvos", "tag": "rows", "submitted_at": "2026-11-09T00:10:00+00:00", "state": "submitted"}
    new = {"job_id": "2", "model_id": MODEL, "task": "ytvos", "tag": "full", "submitted_at": "2026-11-09T02:30:00+00:00", "state": "submitted"}
    other = {"job_id": "3", "model_id": MODEL, "task": "mose", "tag": "full", "submitted_at": "2026-11-09T02:30:00+00:00", "state": "submitted"}
    assert dispatch.superseded_by(old, [old, new, other]) == "2"
    assert dispatch.superseded_by(new, [old, new, other]) is None
    assert dispatch.superseded_by(old, [old, {**new, "state": "failed"}]) is None


def test_the_parts_of_a_chain_share_its_token_in_their_records(root, monkeypatch):
    submitted = []

    def fake_remote(command, **kwargs):
        if command[0] == "sbatch":
            submitted.append(command)
            return subprocess.CompletedProcess(command, 0, f"{100 + len(submitted)}\n", "")
        return subprocess.CompletedProcess(command, 1 if command[0] == "test" else 0, "", "")      # no teacher probe kept: a chain

    monkeypatch.setattr(dispatch, "remote", fake_remote)
    monkeypatch.setattr(dispatch, "copy", lambda *a, **k: None)
    monkeypatch.setattr(dispatch, "can_reach", lambda: True)
    (root / "results" / MODEL / "flops").mkdir(parents=True)
    (root / "results" / MODEL / "flops" / "flops.json").write_text("{}")
    dispatch.run(MODEL, ["ssv2"], "", go=True, jobs=["ssv2", "davis"])
    records = [json.loads(p.read_text()) for p in (root / "jobs").glob("*.json")]
    chain = [r for r in records if r["task"] == "ssv2"]
    assert len(chain) == 2 and chain[0]["chain"] and chain[0]["chain"] == chain[1]["chain"]
    assert [r["chain"] for r in records if r["task"] == "davis"] == [None]


def test_a_chain_is_collected_once_under_the_part_that_finished_it(root, monkeypatch, capsys):
    """The first part trains and scores; the second finds the chain's mark and stops. The second must not push the first out, the
    results must name the first, and a later full run outside the chain still replaces both."""
    (root / "jobs").mkdir()
    part = {"model_id": MODEL, "task": "ssv2_whole", "tag": "full", "out": "/out", "parts": 2, "chain": "abc", "state": "submitted"}
    for job_id, number, second in (("11", 1, 19), ("12", 2, 22)):      # the second part is submitted after the first
        (root / "jobs" / f"{job_id}.json").write_text(json.dumps({**part, "job_id": job_id, "part": number, "submitted_at": f"2026-11-09T06:21:{second}+00:00"}))
    fetched = []
    monkeypatch.setattr(dispatch, "can_reach", lambda: True)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="COMPLETED\n", stderr=""))
    monkeypatch.setattr(dispatch, "fetch_results", lambda job: fetched.append(job["job_id"]))
    dispatch.collect()
    states = {job_id: json.loads((root / "jobs" / f"{job_id}.json").read_text())["state"] for job_id in ("11", "12")}
    assert fetched == ["11"] and states == {"11": "collected", "12": "finished_by_chain"} and "superseded" not in capsys.readouterr().out
    later = {**part, "job_id": "20", "part": 1, "chain": "def", "submitted_at": "2026-11-09T09:00:00+00:00"}
    assert dispatch.superseded_by({**part, "job_id": "11", "part": 1, "submitted_at": "2026-11-09T06:21:19+00:00"}, [later]) == "20"


def test_a_small_run_trains_small_probes_in_both_ssv2_views():
    """The whole-frame SSv2 jobs train their own probes, so a small run must keep them small as well."""
    for task in ("ssv2", "ssv2_own", "ssv2_whole", "ssv2_own_whole"):
        script = dispatch.job_script(RECORD, dispatch.plan(RECORD, [task], {task: "64"})[0], "/code", "/model", "/out")
        assert "--probe-train-videos 6400" in script, task


def test_a_chain_skips_only_on_its_own_finished_folder(tmp_path, monkeypatch):
    """A full rerun into a folder an earlier run finished must not be skipped as done: only this chain's own token counts."""
    from bench.job import run as job_run

    final = tmp_path / "ssv2_whole_full"
    (final / "R-IID_K1_v0_keep").mkdir(parents=True)
    (final / "R-IID_K1_v0_keep" / "result.json").write_text("{}")       # an earlier run's finished results, no token
    record = tmp_path / "record.json"
    record.write_text(json.dumps(RECORD))
    monkeypatch.setenv("BENCH_HEADS", str(tmp_path / "heads"))
    calls = []
    monkeypatch.setattr(job_run, "start_ranks", lambda args: calls.append("started") or 0)
    argv = ["--record", str(record), "--out", str(final), "--task", "flops", "--skip-if-done", "--chain", "abc"]
    monkeypatch.setattr("bench.job.flops.run", lambda *a, **k: calls.append("measured"))
    assert job_run.main(argv) == 0 and "measured" in calls                  # not skipped: the folder is not this chain's
    assert (final / ".chain").read_text() == "abc"
    calls.clear()
    assert job_run.main(argv) == 0 and "measured" not in calls              # the same chain's next part skips
    plans = dispatch.plan(RECORD, ["ssv2_whole"], {}, hours=None)
    plans[0]["gpu_hours"], plans[0]["chain"] = 200.0, "tok"
    assert "--skip-if-done --chain tok" in dispatch.job_script(RECORD, plans[0], "/code", "/model", "/out")


def test_a_rescoring_run_reuses_the_kept_heads_only_where_a_head_is_trained(root, no_remote, capsys):
    dispatch.run(MODEL, [], "", go=False, jobs=["nyu", "davis"], reuse_heads=True)
    out = capsys.readouterr().out
    nyu, davis = out.split("--- the batch job for nyu")[1], out.split("--- the batch job for davis")[1].split("--- the batch job")[0]
    assert "--reuse-heads" in nyu and "--reuse-heads" not in davis


def test_heads_are_not_sent_for_a_model_without_its_training_episodes(root, no_remote, capsys):
    """The heads on a model's output train on its own training episodes; without train_episode those jobs would fail, so they stay."""
    (root / "models" / MODEL / "model.json").write_text(json.dumps({k: v for k, v in RECORD.items() if k != "train_episode"}))
    dispatch.run(MODEL, [], "", go=False, jobs=["davis", "nyu"])
    out = capsys.readouterr().out
    assert "nyu: the record declares no train_episode" in out and "--- the batch job for davis" in out and "--- the batch job for nyu" not in out


def test_nothing_is_sent_while_a_setting_is_missing(root, no_remote, monkeypatch):
    """The code holds no host or folder: a run that would reach the cluster stops first and names what $BENCH_ROOT/paths.json lacks."""
    monkeypatch.setitem(config.CLUSTER, "cluster_python", "__SET_ME__")
    with pytest.raises(SystemExit, match="not set: cluster_python"):
        dispatch.run(MODEL, ["davis"], "", go=True)


def test_a_model_with_still_passes_runs_them_on_still_images_only():
    rec = {**RECORD, "still_passes": 1}
    for task in ("ade", "ade_square", "nyu", "nyu_whole"):
        assert "--passes 1" in dispatch.job_script(rec, dispatch.plan(rec, [task], {})[0], "/code", "/model", "/out")
    for task in ("davis", "ytvos", "mose_whole", "flops"):
        assert "--passes" not in dispatch.job_script(rec, dispatch.plan(rec, [task], {})[0], "/code", "/model", "/out")
    assert "--passes" not in dispatch.job_script(RECORD, dispatch.plan(RECORD, ["nyu"], {})[0], "/code", "/model", "/out")


def test_a_passes_comparison_writes_aside_and_adds_no_flops(root, capsys):
    dispatch.run(MODEL, [], "", go=False, jobs=["davis"], passes=2)
    out = capsys.readouterr().out
    assert "davis_passes2" in out and "--passes 2" in out and "flops" not in out
    with pytest.raises(SystemExit):
        dispatch.run(MODEL, [], "davis=2", go=False, jobs=["davis"], passes=2)


def test_a_passes_comparison_is_kept_aside_and_never_superseded(root, monkeypatch, capsys):
    final = root / "results" / MODEL / "davis" / "U-IID_K1_v0"
    final.mkdir(parents=True)
    (final / "result.json").write_text(json.dumps({"value": 50.0}))
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: (Path(command[-1]).mkdir(parents=True), subprocess.CompletedProcess(command, 0))[1])
    job = {"model_id": MODEL, "task": "davis", "job_id": "9", "out": "/out", "tag": "passes2", "submitted_at": "1"}
    dispatch.fetch_results(job)
    assert json.loads((final / "result.json").read_text()) == {"value": 50.0}
    assert (root / "work" / f"passes2_davis_{MODEL}_9").is_dir()
    later = {"model_id": MODEL, "task": "davis", "job_id": "10", "tag": "full", "submitted_at": "2", "state": "submitted"}
    assert dispatch.superseded_by(job, [job, later]) is None
