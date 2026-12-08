"""Host-only tests for paid-job budgets, order, and failure containment."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location("mantle_runner", Path(__file__).parents[1]/"scripts/run_mantle_smoke.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def options(**kwargs):
    result = dict(training=True, continuing_pilot=False, pilot_first=True, full_cycle=False,
        budget=101376, max_seconds=72000, modes=["attention", "dynamic"], seeds=[0], evaluate=True)
    return SimpleNamespace(**dict(result, **kwargs))


def test_pilots_precede_training_and_restore_before_longer_branch(tmp_path):
    jobs = runner.build_jobs(options(), tmp_path, tmp_path/"source")
    assert [j["name"] for j in jobs[:5]] == ["pilot_b0_s0", "pilot_attention_s0", "pilot_static_s0",
        "pilot_dynamic_s0", "eval_pilot_dynamic_s0_normal"]
    training = [j for j in jobs if j["kind"] == "training" and not j["pilot"]]
    assert [j["mode"] for j in training] == ["attention", "dynamic"]
    assert all(j["budget"] == 101376 for j in training)
    evaluations = [j for j in jobs if j["kind"] == "evaluation" and "train_" in j["name"]]
    assert len(evaluations) == 5
    assert all("cycle_000021/policy.flax" in " ".join(j["command"]) for j in evaluations)
    no_final_eval=runner.build_jobs(options(evaluate=False),tmp_path,tmp_path/"source")
    assert no_final_eval[4]["name"]=="eval_pilot_dynamic_s0_normal"


@pytest.mark.parametrize("pilot,budget,imagined", [(True,9216,300),(False,101376,3600)])
def test_counters_require_all_original_updates(pilot,budget,imagined):
    cycles=budget//4608
    summary=dict(purpose="continuing_corrected_itc_training", stage="complete",test_backend=False,
        completed_cycles=cycles,environment_steps=cycles*4608,
        counters=dict(real_policy=cycles*32,world_model=cycles*1500,tokenizer=cycles*25,imagined_policy=imagined))
    runner.validate_training(summary,budget,pilot)
    summary["counters"]["world_model"]-=1
    with pytest.raises(RuntimeError): runner.validate_training(summary,budget,pilot)


def test_timeout_stops_before_following_job_and_saves_failure(monkeypatch,tmp_path):
    out=tmp_path/"out"
    monkeypatch.setattr("sys.argv",["runner","--source",str(tmp_path),"--out",str(out),"--execute"])
    jobs=[dict(name=name,mode="b0",kind="gate",summary=str(tmp_path/"none"),command=["fake"])
          for name in ("first","second")]
    monkeypatch.setattr(runner,"build_jobs",lambda *args: jobs)
    calls=[]
    def expire(command,**kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(command,kwargs["timeout"])
    monkeypatch.setattr(runner,"run_child",expire)
    with pytest.raises(subprocess.TimeoutExpired): runner.main()
    record=json.loads((out/"run.json").read_text())
    assert record["status"]=="stopped_after_failure"
    assert [r["name"] for r in record["attempts"]]==["first"]
    assert len(calls)==1 and 0<calls[0]["timeout"]<=7200


def test_historical_gate_keeps_original_interaction_counts(tmp_path):
    for full,steps,module in ((False,"65","itc_mantle"),(True,"96","itc_world_model")):
        jobs=runner.build_jobs(options(training=False,pilot_first=False,evaluate=False,full_cycle=full),tmp_path,tmp_path)
        assert len(jobs)==4
        for job in jobs:
            cmd=job["command"]
            assert cmd[cmd.index("--steps")+1]==steps
            assert cmd[cmd.index("-m")+1].endswith(module)


def test_aggregate_artifact_cap_prevents_starting_another_child(monkeypatch,tmp_path):
    out=tmp_path/"out"
    monkeypatch.setattr("sys.argv",["runner","--source",str(tmp_path),"--out",str(out),
        "--training","--artifact-gib","3","--execute"])
    jobs=[dict(name=name,mode="b0",kind="training",pilot=True,budget=9216,
        summary=str(out/name/"summary.json"),command=["fake",name]) for name in ("first","second")]
    monkeypatch.setattr(runner,"build_jobs",lambda *args: jobs)
    monkeypatch.setattr(runner.shutil,"disk_usage",lambda _: SimpleNamespace(free=100*1024**3))
    calls=[]
    def complete(command,**kwargs):
        calls.append(command)
        assert command[-2]=="--artifact-gib" and 1<=int(command[-1])<=2
        directory=out/command[1]
        directory.mkdir()
        with (directory/"bounded_sparse_artifact").open("wb") as stream: stream.truncate(1024**3)
        (directory/"summary.json").write_text(json.dumps(dict(purpose="continuing_corrected_itc_training",
            stage="complete",test_backend=False,environment_steps=9216,completed_cycles=2,
            counters=dict(real_policy=64,world_model=3000,tokenizer=50,imagined_policy=300))))
    monkeypatch.setattr(runner,"run_child",complete)
    with pytest.raises(OSError,match="aggregate artifact allowance"): runner.main()
    record=json.loads((out/"run.json").read_text())
    assert len(calls)==1 and record["attempts"][-1]["status"]=="failed"


def test_actual_child_logs_stop_at_cap_and_timeout_reaps(tmp_path):
    with (tmp_path/"overflow.log").open("xb") as stream:
        with pytest.raises(OSError,match="stdout exceeds"):
            runner.run_child([sys.executable,"-c","import os; os.write(1,b'x'*131072)"],
                cwd=tmp_path,env=None,stdout=stream,timeout=5,log_cap=65536)
    assert (tmp_path/"overflow.log").stat().st_size<=65536
    with (tmp_path/"timeout.log").open("xb") as stream:
        with pytest.raises(subprocess.TimeoutExpired):
            runner.run_child([sys.executable,"-c","import time; time.sleep(5)"],
                cwd=tmp_path,env=None,stdout=stream,timeout=.05)
