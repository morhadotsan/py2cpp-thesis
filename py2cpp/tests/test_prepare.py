"""Step 0: Claude drafts target.py from the user's code (scripted replies instead of Claude, no API calls)."""

import pytest

import config
import prepare
import record
import translate

STATS = ("import numpy as np\n\n\ndef running_mean(x):\n    x = np.asarray(x, dtype=float)\n"
         "    if x.ndim != 1 or x.size == 0:\n        raise ValueError('x must be a non-empty 1-d array')\n"
         "    return np.cumsum(x) / np.arange(1, x.size + 1)\n\n\ndef _helper():\n    pass\n")


def good_draft():
    """The starter file, with run() calling the user's function, as a reply would contain it."""
    template = (config.CPP_DIR / "target_template.py").read_text()
    start, end = template.index("def run(x):"), template.index("def discovery_inputs")
    return (template[:start].replace("import numpy as np", "import numpy as np\n\nfrom stats import running_mean")
            + "def run(x):\n    return running_mean(x)\n\n\n" + template[end:])


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "stats.py").write_text(STATS)
    return tmp_path


@pytest.fixture
def replies(monkeypatch):
    script, prompts = [], []

    def ask(messages, model=None, effort=None, label=""):
        prompts.append(messages[-1]["content"])
        text = script.pop(0)
        return {"text": text, "content": text, "cost_usd": 0.01}

    monkeypatch.setattr(translate, "ask", ask)
    return script, prompts


def python(code):
    return f"Here is target.py.\n```python\n{code}```\n"


def test_functions_lists_the_public_top_level_functions(folder):
    assert prepare.functions(folder / "stats.py") == ["running_mean"]


def test_a_working_draft_becomes_target_py_and_the_pipeline_can_use_it(folder, replies):
    script, prompts = replies
    script.append(python(good_draft()))
    result = prepare.draft_target(folder, "stats.py", "running_mean")
    assert result["ok"] and len(result["attempts"]) == 1 and result["cost_usd"] == 0.01
    assert "def running_mean" in prompts[0] and "def holdout_inputs" in prompts[0]  # user's code and the example
    assert record.record(str(folder))["cases"] == {"test": 6, "holdout": 6, "outside": 2}


def test_the_prompt_the_user_edited_is_the_one_sent(folder, replies):
    script, prompts = replies
    script.append(python(good_draft()))
    prompt = prepare.build_prompt(folder, "stats.py", "running_mean")
    assert "def running_mean" in prompt and "def holdout_inputs" in prompt  # the user's code and the example
    edited = prompt.replace("24 to 60 valid inputs", "30 valid inputs")
    assert prepare.draft_target(folder, "stats.py", "running_mean", prompt=edited)["ok"]
    assert prompts == [edited]
    assert (config.work_dir(str(folder)) / "prepare_prompt.txt").read_text() == edited


def test_a_broken_draft_goes_back_with_its_problem(folder, replies):
    script, prompts = replies
    broken = good_draft().replace("def holdout_inputs", "def holdout_cases")
    script += [python(broken), python(good_draft())]
    result = prepare.draft_target(folder, "stats.py", "running_mean")
    assert result["ok"] and [a["ok"] for a in result["attempts"]] == [False, True]
    assert "no function holdout_inputs()" in prompts[1]


def test_a_draft_that_never_works_is_kept_aside_and_target_py_is_never_overwritten(folder, replies):
    script, prompts = replies
    raising = good_draft().replace("return running_mean(x)", "return running_mean(x[::2] * 'a')")
    script += [python(raising), "no code at all", python(raising)]
    result = prepare.draft_target(folder, "stats.py", "running_mean")
    assert not result["ok"] and len(result["attempts"]) == 1 + prepare.MAX_REPAIRS
    assert "exactly one ```python block" in prompts[2] and "TypeError" in prompts[1]
    assert (folder / "target_draft.py").exists() and not (folder / "target.py").exists()
    (folder / "target.py").write_text("# the user's own file\n")
    with pytest.raises(FileExistsError):
        prepare.draft_target(folder, "stats.py", "running_mean")
    assert (folder / "target.py").read_text() == "# the user's own file\n"
