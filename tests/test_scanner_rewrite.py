import ast
import textwrap

import pytest

from hfpin.rewrite import pin_source
from hfpin.scanner import scan_source

SHA = "a" * 40


def scan(code, path="<string>"):
    return list(scan_source(textwrap.dedent(code), path))


@pytest.mark.parametrize(
    "code, repo_id, repo_type",
    [
        ('AutoModel.from_pretrained("org/model")', "org/model", "model"),
        ('AutoTokenizer.from_pretrained(pretrained_model_name_or_path="gpt2")', "gpt2", "model"),
        ('PeftModel.from_pretrained(base, "org/adapter")', "org/adapter", "model"),
        ('SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")', "sentence-transformers/all-MiniLM-L6-v2", "model"),
        ('pipeline("text-generation", model="org/model")', "org/model", "model"),
        ('pipeline("text-generation", "org/model")', "org/model", "model"),
        ('hf_hub_download("org/model", "config.json")', "org/model", "model"),
        ('snapshot_download(repo_id="org/data", repo_type="dataset")', "org/data", "dataset"),
        ('datasets.load_dataset("org/data", split="train")', "org/data", "dataset"),
    ],
)
def test_detects_hub_downloads(code, repo_id, repo_type):
    [finding] = scan(code)
    assert (finding.repo_id, finding.repo_type, finding.status) == (repo_id, repo_type, "unpinned")


@pytest.mark.parametrize(
    "code",
    [
        'load_dataset("csv", data_files="train.csv")',
        "AutoModel.from_pretrained(model_name)",
        'AutoModel.from_pretrained("./checkpoints/run-1")',
        'AutoModel.from_pretrained("org/model", revision=REVISION)',
        'AutoModel.from_pretrained("org/model")  # hfpin: ignore',
        'pipeline("sentiment-analysis")',
        'other_function("org/model")',
    ],
)
def test_ignores_non_hub_or_unknown_calls(code):
    assert scan(code) == []


def test_skips_existing_local_directory(tmp_path):
    (tmp_path / "my-model").mkdir()
    assert scan('AutoModel.from_pretrained("my-model")', str(tmp_path / "train.py")) == []


def test_classifies_revisions():
    findings = scan(
        f"""
        AutoModel.from_pretrained("org/a", revision="{SHA}")
        AutoModel.from_pretrained("org/b", revision="v1.0")
        AutoModel.from_pretrained("org/c")
        """
    )
    assert [f.status for f in findings] == ["pinned", "mutable", "unpinned"]


def test_trust_remote_code_flag():
    on, off = scan(
        """
        AutoModel.from_pretrained("org/a", trust_remote_code=True)
        AutoModel.from_pretrained("org/b", trust_remote_code=False)
        """
    )
    assert on.trust_remote_code and not off.trust_remote_code


def pin(code):
    code = textwrap.dedent(code)
    result = pin_source(code, [(f, SHA) for f in scan_source(code)])
    ast.parse(result)
    return result


def test_pin_inline_call():
    assert pin('m = AutoModel.from_pretrained("org/m", dtype="auto")\n') == (
        f'm = AutoModel.from_pretrained("org/m", dtype="auto", revision="{SHA}")\n'
    )


def test_pin_replaces_mutable_revision_keeping_quotes():
    assert pin("m = AutoModel.from_pretrained('org/m', revision='main')\n") == (
        f"m = AutoModel.from_pretrained('org/m', revision='{SHA}')\n"
    )


def test_pin_one_argument_per_line_with_trailing_comma():
    assert pin(
        """\
        m = AutoModel.from_pretrained(
            "org/m",
            dtype="auto",
        )
        """
    ) == textwrap.dedent(
        f"""\
        m = AutoModel.from_pretrained(
            "org/m",
            dtype="auto",
            revision="{SHA}",
        )
        """
    )


def test_pin_one_argument_per_line_without_trailing_comma():
    assert pin(
        """\
        m = AutoModel.from_pretrained(
            "org/m"
        )
        """
    ) == textwrap.dedent(
        f"""\
        m = AutoModel.from_pretrained(
            "org/m",
            revision="{SHA}"
        )
        """
    )


def test_pin_handles_multiple_calls_and_non_ascii_text():
    result = pin('a = ("é", AutoTokenizer.from_pretrained("org/t"), AutoModel.from_pretrained("org/m"))\n')
    assert result == (
        f'a = ("é", AutoTokenizer.from_pretrained("org/t", revision="{SHA}"), '
        f'AutoModel.from_pretrained("org/m", revision="{SHA}"))\n'
    )
