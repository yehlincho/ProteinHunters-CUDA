"""`proteinhunters-generate --help` shows the options most runs set; --help-all shows every option."""

import pytest

from proteinhunters import doctor
from proteinhunters.workflows import generate, predict

COMMON = [
    "--workflow",
    "--model",
    "--target-seq",
    "--binder-length",
    "--designs",
    "--cycles",
    "--mpnn-samples",
    "--hallucination-steps",
    "--hallucination-lr",
    "--output",
]
ADVANCED = [
    "--hallucination-w-apo",
    "--mpnn-temperature",
    "--fold-workers",
    "--cycle-template",
]


def help_text(capsys, argv):
    with pytest.raises(SystemExit) as stop:
        generate.main(argv)
    assert stop.value.code == 0
    return capsys.readouterr().out


def test_help_shows_common_options_and_hides_advanced_ones(capsys):
    text = help_text(capsys, ["--help"])
    assert all(option in text for option in COMMON)
    assert not any(option in text for option in ADVANCED)
    assert "--help-all" in text


def test_help_all_shows_every_option(capsys):
    text = help_text(capsys, ["--help-all"])
    assert all(option in text for option in COMMON + ADVANCED)


def test_every_option_still_parses_when_hidden():
    parser = generate.build_parser()
    minimal = ["--model", "boltz2", "--target-seq", "ACDEFGHIK", "--output", "x"]
    args = parser.parse_args(
        minimal + ["--mpnn-temperature", "0.2", "--fold-workers", "3"]
    )
    assert args.mpnn_temperature == 0.2 and args.fold_workers == 3


def test_every_common_option_exists():
    known = {o for a in generate.build_parser()._actions for o in a.option_strings}
    assert set(generate.COMMON_OPTIONS) <= known


def test_hidden_options_in_an_exclusive_group_still_conflict():
    parser = generate.build_parser()
    generate.hide_advanced_options(parser)
    minimal = ["--model", "boltz2", "--target-seq", "ACDEFGHIK", "--output", "x"]
    with pytest.raises(SystemExit):
        parser.parse_args(minimal + ["--apo-check", "--no-apo-check"])


def test_short_help_has_no_empty_section(capsys):
    text = help_text(capsys, ["--help"])
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.endswith(":") and not line.startswith(" ") and index + 1 < len(lines):
            following = [other for other in lines[index + 1 :] if other.strip()]
            assert following and following[0].startswith(" "), line
            assert following[0].lstrip().startswith("-") or index + 2 < len(lines), line
    assert "--mpnn-model" in text
    assert "binaries and paths:" not in text
    assert "target objectives and structural requirements:" not in text
    for heading in (
        "run and output:",
        "target and binder:",
        "cycling (Protein-Hunter):",
        "hallucination (BoltzDesign1):",
        "antibody and CDRs:",
    ):
        assert heading in text


@pytest.mark.parametrize(
    "builder",
    [generate.build_parser, predict.build_parser, doctor.build_parser],
)
def test_every_cli_option_has_help_text(builder):
    parser = builder()
    undocumented = [
        "/".join(action.option_strings)
        for action in parser._actions
        if action.option_strings and not (action.help or "").strip()
    ]
    assert undocumented == []


def test_hallucination_steps_help_matches_generation_default(capsys):
    from proteinhunters.hallucination_recipes import GENERATION_DEFAULTS

    text = help_text(capsys, ["--help"])
    expected = f"(default {GENERATION_DEFAULTS['hallucination_steps']})"
    assert expected in text
    assert "(default 125)" not in text
