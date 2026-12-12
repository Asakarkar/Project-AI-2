import json

import pytest

from src.cli import main


def test_help_lists_commands(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    output = capsys.readouterr().out

    assert "config" in output
    assert "system-info" in output


def test_system_info_does_not_require_dataset(capsys):
    assert main(["system-info"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert "python" in result
    assert "pytorch_available" in result
    assert "cuda_available" in result
    assert "gpus" in result
