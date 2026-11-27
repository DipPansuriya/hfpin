import json

import pytest

from hfpin import cli
from hfpin.hub import RepoInfo, RepoNotFound

SHA = "b" * 40
REPOS = {
    "google-bert/bert-base-uncased": RepoInfo("google-bert/bert-base-uncased", SHA, "apache-2.0", False),
    "bert-base-uncased": RepoInfo("google-bert/bert-base-uncased", SHA, "apache-2.0", False),
    "old-org/model": RepoInfo("new-org/model", SHA, "mit", False),
    "new-org/model": RepoInfo("new-org/model", SHA, "mit", False),
    "gsm8k": RepoInfo("openai/gsm8k", SHA, "mit", False),
    "openai/gsm8k": RepoInfo("openai/gsm8k", SHA, "mit", False),
    "org/nc-model": RepoInfo("org/nc-model", SHA, "cc-by-nc-4.0", True),
}


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch):
    def resolve(self, repo_id, repo_type="model", revision="main"):
        if repo_id not in REPOS:
            raise RepoNotFound(f"{repo_type} '{repo_id}' at revision '{revision}' not found on the Hub")
        return REPOS[repo_id]

    monkeypatch.setattr(cli.Hub, "resolve", resolve)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text(
        'tok = AutoTokenizer.from_pretrained("bert-base-uncased")\n'
        'model = AutoModel.from_pretrained("org/nc-model", trust_remote_code=True)\n'
    )
    return tmp_path


def test_check_reports_unpinned_and_fails(project, capsys):
    assert cli.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "train.py:1:7: unpinned model 'bert-base-uncased'" in out
    assert "warning: trust_remote_code runs Python code from 'org/nc-model'" in out
    assert "Run `hfpin pin` to fix." in out


def test_check_json_with_license_policy(project, capsys):
    assert cli.main(["check", "--format", "json", "--deny-license", "cc-by-nc*"]) == 1
    kinds = {(p["repo_id"], p["kind"]) for p in json.loads(capsys.readouterr().out)}
    assert ("org/nc-model", "license") in kinds
    assert ("org/nc-model", "gated") in kinds
    assert ("bert-base-uncased", "license") not in kinds


def test_check_github_annotations(project, capsys):
    cli.main(["check", "--format", "github"])
    assert "::error file=train.py,line=1,col=7,title=hfpin unpinned::" in capsys.readouterr().out


def test_pin_then_check_passes(project, capsys):
    assert cli.main(["pin"]) == 0
    assert f'from_pretrained("bert-base-uncased", revision="{SHA}")' in (project / "train.py").read_text()
    assert "(now 'google-bert/bert-base-uncased', use --rename)" in capsys.readouterr().err
    assert cli.main(["check"]) == 0


def test_pin_dry_run_does_not_write(project, capsys):
    before = (project / "train.py").read_text()
    assert cli.main(["pin", "--dry-run"]) == 0
    assert (project / "train.py").read_text() == before
    assert f'+tok = AutoTokenizer.from_pretrained("bert-base-uncased", revision="{SHA}")' in capsys.readouterr().out


def test_pin_skips_missing_repo(project, capsys):
    (project / "other.py").write_text('m = AutoModel.from_pretrained("org/made-up-model")\n')
    assert cli.main(["pin"]) == 1
    assert "not found on the Hub" in capsys.readouterr().err
    assert "revision" not in (project / "other.py").read_text()


def test_check_online_flags_missing_repo(project, capsys):
    (project / "other.py").write_text(f'm = AutoModel.from_pretrained("org/made-up-model", revision="{SHA}")\n')
    assert cli.main(["check", "--online", "other.py"]) == 1
    assert "made-up name?" in capsys.readouterr().out


def test_check_online_flags_renamed_ids(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.py").write_text(
        f'ds = load_dataset("gsm8k", "main", revision="{SHA}")\n'
        f'm = AutoModel.from_pretrained("old-org/model", revision="{SHA}")\n'
    )
    assert cli.main(["check", "--online"]) == 1
    out = capsys.readouterr().out
    assert "data.py:1:6: 'gsm8k' is a legacy id for 'openai/gsm8k'" in out
    assert "data.py:2:5: warning: 'old-org/model' was renamed to 'new-org/model'" in out
    assert "Run `hfpin pin --rename` to fix." in out


def test_pin_rename_fixes_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.py").write_text(
        "ds = load_dataset('gsm8k', 'main')\n"
        f'm = AutoModel.from_pretrained("old-org/model", revision="{SHA}")\n'
    )
    assert cli.main(["pin", "--rename"]) == 0
    assert (tmp_path / "data.py").read_text() == (
        f"ds = load_dataset('openai/gsm8k', 'main', revision=\"{SHA}\")\n"
        f'm = AutoModel.from_pretrained("new-org/model", revision="{SHA}")\n'
    )
    assert cli.main(["check", "--online"]) == 0
