from tools.prepare_test_data import main as prepare_main
from tools.run_benchmark import main as benchmark_main


def test_expected_configuration_errors_are_actionable_without_traceback(tmp_path, capsys):
    assert benchmark_main(["--limit", "0"]) == 2
    error = capsys.readouterr().err
    assert "--limit must be positive" in error and "Traceback" not in error
    path = tmp_path / "bad.yaml"
    path.write_text("dataset: [broken\n")
    assert prepare_main(["--config", str(path)]) == 2
    error = capsys.readouterr().err
    assert "Preparation failed" in error and "Traceback" not in error
