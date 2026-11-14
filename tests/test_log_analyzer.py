import re
from unittest.mock import Mock

import requests

from log_analyzer import LogAnalyzer


def test_parse_pytest_output_extracts_counts_failures_and_timestamps(tmp_path):
    log_file = tmp_path / "pytest.log"
    log_file.write_text(
        """FAILED test_api.py::test_read - AssertionError: bad result
PASSED test_api.py::test_write
[12:34:56] [12:35:01]
2 passed, 1 failed, 1 error in 0.42s
"""
    )
    analyzer = LogAnalyzer()

    result = analyzer.parse_pytest_output(str(log_file))

    assert result == {
        "total_tests": 3,
        "passed": 2,
        "failed": 1,
        "errors": [{"count": 1}],
        "failures": [
            {"test": "test_api.py::test_read", "error": "AssertionError: bad result"}
        ],
        "timestamps": ["12:34:56", "12:35:01"],
    }
    assert analyzer.failures == result["failures"]
    assert analyzer.test_logs == [log_file.read_text()]


def test_parse_pytest_output_truncates_failure_messages_to_200_characters(tmp_path):
    message = "x" * 250
    log_file = tmp_path / "pytest.log"
    log_file.write_text(f"FAILED test_example - {message}\n")

    result = LogAnalyzer().parse_pytest_output(str(log_file))

    assert result["failures"][0]["error"] == message[:200]


def test_parse_pytest_output_returns_empty_result_for_missing_file(tmp_path):
    analyzer = LogAnalyzer()

    result = analyzer.parse_pytest_output(str(tmp_path / "missing.log"))

    assert result == {
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "errors": [],
        "failures": [],
        "timestamps": [],
    }
    assert analyzer.test_logs == []


def test_parse_dut_logs_extracts_issue_categories(tmp_path):
    log_file = tmp_path / "dut.log"
    log_file.write_text("[ERROR] Internal fault [WARN] Temperature is high [CRITICAL] Watchdog triggered")
    analyzer = LogAnalyzer()

    result = analyzer.parse_dut_logs(str(log_file))

    assert result["errors"] == ["Internal fault "]
    assert result["warnings"] == ["Temperature is high "]
    assert result["critical_events"] == ["Watchdog triggered"]
    assert result["memory_issues"] == []
    assert result["timeout_events"] == []
    assert analyzer.dut_logs == [log_file.read_text()]


def test_parse_dut_logs_extracts_memory_and_timeout_events(tmp_path):
    analyzer = LogAnalyzer()
    memory_log = tmp_path / "memory.log"
    memory_log.write_text("Memory low")
    timeout_log = tmp_path / "timeout.log"
    timeout_log.write_text("Operation timeout")

    assert analyzer.parse_dut_logs(str(memory_log))["memory_issues"] == ["Memory low"]
    assert analyzer.parse_dut_logs(str(timeout_log))["timeout_events"] == ["Operation timeout"]


def test_parse_dut_logs_returns_empty_categories_for_missing_file(tmp_path):
    result = LogAnalyzer().parse_dut_logs(str(tmp_path / "missing.log"))

    assert result == {
        "errors": [],
        "warnings": [],
        "critical_events": [],
        "memory_issues": [],
        "timeout_events": [],
    }


def test_parse_framework_logs_extracts_framework_issue_categories(tmp_path):
    log_file = tmp_path / "framework.log"
    log_file.write_text(
        """setup error [fixture]
teardown failed [cleanup]
fixture initialization error [details]
AssertionError: expected value\n\nTraceback details
slow operation took too long [timing]
"""
    )

    result = LogAnalyzer().parse_framework_logs(str(log_file))

    assert result["setup_errors"] == ["setup error "]
    assert result["teardown_errors"] == ["teardown failed "]
    assert result["fixture_issues"] == ["fixture initialization error "]
    assert result["assertion_failures"] == ["expected value"]
    assert result["performance_issues"] == ["slow operation took too long "]


def test_parse_framework_logs_returns_empty_categories_for_missing_file(tmp_path):
    result = LogAnalyzer().parse_framework_logs(str(tmp_path / "missing.log"))

    assert result == {
        "setup_errors": [],
        "teardown_errors": [],
        "fixture_issues": [],
        "assertion_failures": [],
        "performance_issues": [],
    }


def test_create_analysis_prompt_includes_summary_and_caps_failures_at_five():
    pytest_data = {
        "total_tests": 8,
        "passed": 3,
        "failed": 5,
        "failures": [
            {"test": f"test_{i}", "error": f"failure_{i}"} for i in range(6)
        ],
    }
    dut_data = {"errors": ["one"], "critical_events": ["critical"]}
    framework_data = {"assertion_failures": ["assertion"]}

    prompt = LogAnalyzer().create_analysis_prompt(pytest_data, dut_data, framework_data)

    assert "Total Tests: 8" in prompt
    assert "Passed: 3" in prompt
    assert "Failed: 5" in prompt
    assert "Test: test_4" in prompt
    assert "Test: test_5" not in prompt
    assert "Critical Events: 1" in prompt
    assert "Errors: 1" in prompt
    assert "Assertion Failures: 1" in prompt


def test_query_llm_posts_expected_payload_and_returns_response(monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"response": "Root cause found"}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    analyzer = LogAnalyzer(model="qwen", api_endpoint="http://ollama:11434")

    result = analyzer.query_llm("Investigate failure")

    assert result == "Root cause found"
    post.assert_called_once_with(
        "http://ollama:11434/api/generate",
        json={
            "model": "qwen",
            "prompt": "Investigate failure",
            "stream": False,
            "temperature": 0.7,
            "top_p": 0.9,
        },
        timeout=300,
    )


def test_query_llm_returns_error_for_non_200_response(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(return_value=Mock(status_code=503)))

    assert LogAnalyzer().query_llm("prompt") == "Error: Unable to query LLM"


def test_query_llm_returns_service_unavailable_for_connection_error(monkeypatch):
    monkeypatch.setattr(
        requests,
        "post",
        Mock(side_effect=requests.exceptions.ConnectionError("offline")),
    )

    assert LogAnalyzer().query_llm("prompt") == "Error: LLM service not available"


def test_query_llm_returns_message_for_unexpected_exception(monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=ValueError("invalid response")))

    assert LogAnalyzer().query_llm("prompt") == "Error: invalid response"


def test_generate_summary_report_includes_statistics_issues_and_analysis():
    analyzer = LogAnalyzer(model="qwen")
    pytest_data = {
        "total_tests": 4,
        "passed": 2,
        "failed": 2,
        "failures": [{"test": "test_api", "error": "AssertionError: wrong value"}],
    }
    dut_data = {"critical_events": ["watchdog triggered"], "errors": ["memory fault"]}
    framework_data = {"assertion_failures": ["expected 1, got 2"]}

    report = analyzer.generate_summary_report(
        pytest_data, dut_data, framework_data, "Root cause: device reset"
    )

    assert "| Total Tests | 4 |" in report
    assert "| Success Rate | 50.0% |" in report
    assert "| test_api | AssertionError: wrong value |" in report
    assert "Critical Events:** 1" in report
    assert "watchdog triggered" in report
    assert "Assertion Failures:** 1" in report
    assert "Root cause: device reset" in report
    assert "Based on advanced analysis using qwen model" in report
    assert re.search(r"\*\*Generated:\*\* \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", report)


def test_generate_summary_report_handles_no_tests_or_failures():
    report = LogAnalyzer().generate_summary_report({}, {}, {}, "No analysis")

    assert "| Total Tests | 0 |" in report
    assert "| Success Rate | 0.0% |" in report
    assert "No failures recorded." in report


def test_save_report_writes_utf8_content(tmp_path):
    output = tmp_path / "report.md"
    report = "Résumé: analysis complete"

    LogAnalyzer().save_report(report, str(output))

    assert output.read_text(encoding="utf-8") == report


def test_analyze_runs_pipeline_saves_and_returns_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pytest_log = tmp_path / "pytest.log"
    pytest_log.write_text("1 passed in 0.1s")
    dut_log = tmp_path / "dut.log"
    dut_log.write_text("[ERROR] device error")
    framework_log = tmp_path / "framework.log"
    framework_log.write_text("AssertionError: unexpected value")
    analyzer = LogAnalyzer(model="test-model")
    monkeypatch.setattr(analyzer, "query_llm", lambda prompt: "Analysis from test")

    report = analyzer.analyze(str(pytest_log), str(dut_log), str(framework_log))

    assert "Analysis from test" in report
    assert "Based on advanced analysis using test-model model" in report
    assert (tmp_path / "test_failure_summary.md").read_text() == report
    assert "TEST FAILURE SUMMARY - CONSOLE OUTPUT" in capsys.readouterr().out


def test_print_console_summary_displays_report(capsys):
    LogAnalyzer().print_console_summary("Report body")

    output = capsys.readouterr().out
    assert "TEST FAILURE SUMMARY - CONSOLE OUTPUT" in output
    assert "Report body" in output
