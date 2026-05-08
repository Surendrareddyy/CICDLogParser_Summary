"""
CICD Log Parser and Analyzer
Analyzes DUT and Test Framework logs upon pytest failure
Uses Llama or Qwen models to generate intelligent summaries
"""

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import requests


class LogAnalyzer:
    """Analyzes pytest logs and generates summaries using LLM models"""
    
    def __init__(self, model: str = "llama2", api_endpoint: str = "http://localhost:11434"):
        """
        Initialize the log analyzer
        
        Args:
            model: Model to use ('llama2' or 'qwen3.6')
            api_endpoint: Ollama API endpoint for local models
        """
        self.model = model
        self.api_endpoint = api_endpoint
        self.failures: List[Dict] = []
        self.test_logs: List[str] = []
        self.dut_logs: List[str] = []
        
    def parse_pytest_output(self, log_file: str) -> Dict:
        """
        Parse pytest output and extract failure information
        
        Args:
            log_file: Path to pytest log file
            
        Returns:
            Dictionary containing parsed failure data
        """
        print(f"[*] Parsing pytest output from {log_file}...")
        
        failure_data = {
            "total_tests": 0,
            "passed": 0,
            "failed": 0,
            "errors": [],
            "failures": [],
            "timestamps": []
        }
        
        try:
            with open(log_file, 'r') as f:
                content = f.read()
                self.test_logs.append(content)
        except FileNotFoundError:
            print(f"[!] Log file not found: {log_file}")
            return failure_data
        
        # Extract test counts
        passed_match = re.search(r'(\d+) passed', content)
        failed_match = re.search(r'(\d+) failed', content)
        error_match = re.search(r'(\d+) error', content)
        
        if passed_match:
            failure_data["passed"] = int(passed_match.group(1))
        if failed_match:
            failure_data["failed"] = int(failed_match.group(1))
        if error_match:
            failure_data["errors"].append({"count": int(error_match.group(1))})
            
        failure_data["total_tests"] = failure_data["passed"] + failure_data["failed"]
        
        # Extract failure details
        failure_pattern = r'FAILED\s+([\w:\.]+)\s*-\s*(.*?)(?=FAILED|PASSED|ERROR|$)'
        failures = re.findall(failure_pattern, content, re.DOTALL)
        
        for test_name, error_msg in failures:
            failure_data["failures"].append({
                "test": test_name.strip(),
                "error": error_msg.strip()[:200]  # First 200 chars of error
            })
        
        # Extract timestamps
        timestamp_pattern = r'\[(\d{2}:\d{2}:\d{2})\]'
        timestamps = re.findall(timestamp_pattern, content)
        failure_data["timestamps"] = timestamps
        
        self.failures = failure_data["failures"]
        return failure_data

    def parse_dut_logs(self, log_file: str) -> Dict:
        """
        Parse DUT (Device Under Test) logs
        
        Args:
            log_file: Path to DUT log file
            
        Returns:
            Dictionary containing DUT log data
        """
        print(f"[*] Parsing DUT logs from {log_file}...")
        
        dut_data = {
            "errors": [],
            "warnings": [],
            "critical_events": [],
            "memory_issues": [],
            "timeout_events": []
        }
        
        try:
            with open(log_file, 'r') as f:
                content = f.read()
                self.dut_logs.append(content)
        except FileNotFoundError:
            print(f"[!] DUT log file not found: {log_file}")
            return dut_data
        
        # Extract error patterns
        error_pattern = r'\[ERROR\]\s*(.*?)(?=\[|$)'
        dut_data["errors"] = re.findall(error_pattern, content)
        
        # Extract warnings
        warning_pattern = r'\[WARN\]\s*(.*?)(?=\[|$)'
        dut_data["warnings"] = re.findall(warning_pattern, content)
        
        # Extract critical events
        critical_pattern = r'\[CRITICAL\]\s*(.*?)(?=\[|$)'
        dut_data["critical_events"] = re.findall(critical_pattern, content)
        
        # Memory issues
        memory_pattern = r'(.*?[Mm]emory.*?(?:failure|error|low).*?)(?=\[|$)'
        dut_data["memory_issues"] = re.findall(memory_pattern, content)
        
        # Timeout events
        timeout_pattern = r'(.*?[Tt]imeout.*?)(?=\[|$)'
        dut_data["timeout_events"] = re.findall(timeout_pattern, content)
        
        return dut_data

    def parse_framework_logs(self, log_file: str) -> Dict:
        """
        Parse Test Framework logs
        
        Args:
            log_file: Path to framework log file
            
        Returns:
            Dictionary containing framework log data
        """
        print(f"[*] Parsing Test Framework logs from {log_file}...")
        
        framework_data = {
            "setup_errors": [],
            "teardown_errors": [],
            "fixture_issues": [],
            "assertion_failures": [],
            "performance_issues": []
        }
        
        try:
            with open(log_file, 'r') as f:
                content = f.read()
        except FileNotFoundError:
            print(f"[!] Framework log file not found: {log_file}")
            return framework_data
        
        # Setup/Teardown errors
        setup_pattern = r'(setup.*?(?:error|failed).*?)(?=\[|$)'
        framework_data["setup_errors"] = re.findall(setup_pattern, content, re.IGNORECASE)
        
        teardown_pattern = r'(teardown.*?(?:error|failed).*?)(?=\[|$)'
        framework_data["teardown_errors"] = re.findall(teardown_pattern, content, re.IGNORECASE)
        
        # Fixture issues
        fixture_pattern = r'(fixture.*?(?:error|failed).*?)(?=\[|$)'
        framework_data["fixture_issues"] = re.findall(fixture_pattern, content, re.IGNORECASE)
        
        # Assertion failures
        assertion_pattern = r'AssertionError:\s*(.*?)(?=\n\n|$)'
        framework_data["assertion_failures"] = re.findall(assertion_pattern, content)
        
        # Performance issues
        perf_pattern = r'(.*?(?:slow|performance|timeout|duration).*?)(?=\[|$)'
        framework_data["performance_issues"] = re.findall(perf_pattern, content, re.IGNORECASE)
        
        return framework_data

    def create_analysis_prompt(self, pytest_data: Dict, dut_data: Dict, framework_data: Dict) -> str:
        """
        Create intelligent prompts for LLM analysis
        
        Args:
            pytest_data: Parsed pytest data
            dut_data: Parsed DUT logs
            framework_data: Parsed framework logs
            
        Returns:
            Formatted prompt for LLM
        """
        prompt = f"""
Analyze the following test failure data and provide a comprehensive root cause analysis:

TEST EXECUTION SUMMARY:
- Total Tests: {pytest_data.get('total_tests', 0)}
- Passed: {pytest_data.get('passed', 0)}
- Failed: {pytest_data.get('failed', 0)}

FAILED TEST CASES ({len(pytest_data.get('failures', []))})
"""
        
        for i, failure in enumerate(pytest_data.get('failures', [])[:5], 1):
            prompt += f"\n{i}. Test: {failure['test']}\n   Error: {failure['error'][:150]}"
        
        prompt += f"""

DEVICE UNDER TEST (DUT) ISSUES:
- Critical Events: {len(dut_data.get('critical_events', []))}
- Errors: {len(dut_data.get('errors', []))}
- Warnings: {len(dut_data.get('warnings', []))}
- Memory Issues: {len(dut_data.get('memory_issues', []))}
- Timeout Events: {len(dut_data.get('timeout_events', []))}

TEST FRAMEWORK ISSUES:
- Setup Errors: {len(framework_data.get('setup_errors', []))}
- Teardown Errors: {len(framework_data.get('teardown_errors', []))}
- Fixture Issues: {len(framework_data.get('fixture_issues', []))}
- Assertion Failures: {len(framework_data.get('assertion_failures', []))}
- Performance Issues: {len(framework_data.get('performance_issues', []))}

ANALYSIS REQUIRED:
1. What are the root causes of the test failures?
2. Are the failures due to DUT issues, framework issues, or test code issues?
3. What are the top 3 recommendations to fix these failures?
4. Are there patterns in the failures that suggest systemic issues?
5. What is the severity level of these failures (Critical/High/Medium/Low)?

Provide a structured analysis with clear sections and actionable insights.
"""
        return prompt

    def query_llm(self, prompt: str) -> str:
        """
        Query the LLM model for analysis
        
        Args:
            prompt: Analysis prompt
            
        Returns:
            LLM response
        """
        print(f"[*] Querying {self.model} model for analysis...")
        
        try:
            # Using Ollama API for local models
            response = requests.post(
                f"{self.api_endpoint}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.7,
                    "top_p": 0.9
                },
                timeout=300
            )
            
            if response.status_code == 200:
                return response.json().get("response", "No response from model")
            else:
                print(f"[!] LLM API error: {response.status_code}")
                return "Error: Unable to query LLM"
                
        except requests.exceptions.ConnectionError:
            print(f"[!] Could not connect to Ollama at {self.api_endpoint}")
            print("[*] Make sure Ollama is running: ollama serve")
            return "Error: LLM service not available"
        except Exception as e:
            print(f"[!] Error querying LLM: {str(e)}")
            return f"Error: {str(e)}"

    def generate_summary_report(self, pytest_data: Dict, dut_data: Dict, 
                               framework_data: Dict, llm_analysis: str) -> str:
        """
        Generate comprehensive markdown summary report
        
        Args:
            pytest_data: Parsed pytest data
            dut_data: Parsed DUT logs
            framework_data: Parsed framework logs
            llm_analysis: LLM analysis results
            
        Returns:
            Markdown formatted report
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""# Test Execution Failure Summary Report
**Generated:** {timestamp}

## Executive Summary
A comprehensive analysis of test failures has been completed. This report provides insights into failures at the pytest level, DUT (Device Under Test) level, and Test Framework level.

## Test Execution Statistics
| Metric | Value |
|--------|-------|
| Total Tests | {pytest_data.get('total_tests', 0)} |
| Passed | {pytest_data.get('passed', 0)} |
| Failed | {pytest_data.get('failed', 0)} |
| Success Rate | {(pytest_data.get('passed', 0) / max(pytest_data.get('total_tests', 1), 1) * 100):.1f}% |

## Failed Test Cases
"""
        
        if pytest_data.get('failures'):
            report += "\n| Test Name | Error Message |\n|-----------|---------------|\n"
            for failure in pytest_data.get('failures', [])[:10]:
                test_name = failure['test'][:50]
                error_msg = failure['error'][:100].replace('\n', ' ')
                report += f"| {test_name} | {error_msg} |\n"
        else:
            report += "\nNo failures recorded.\n"

        report += f"""

## Device Under Test (DUT) Analysis
### Issues Summary
- **Critical Events:** {len(dut_data.get('critical_events', []))}
- **Errors:** {len(dut_data.get('errors', []))}
- **Warnings:** {len(dut_data.get('warnings', []))}
- **Memory Issues:** {len(dut_data.get('memory_issues', []))}
- **Timeout Events:** {len(dut_data.get('timeout_events', []))}

"""
        
        if dut_data.get('critical_events'):
            report += "### Critical Events\n"
            for event in dut_data.get('critical_events', [])[:5]:
                report += f"- {event[:80]}\n"

        report += f"""

## Test Framework Analysis
### Issues Summary
- **Setup Errors:** {len(framework_data.get('setup_errors', []))}
- **Teardown Errors:** {len(framework_data.get('teardown_errors', []))}
- **Fixture Issues:** {len(framework_data.get('fixture_issues', []))}
- **Assertion Failures:** {len(framework_data.get('assertion_failures', []))}
- **Performance Issues:** {len(framework_data.get('performance_issues', []))}

"""
        
        if framework_data.get('assertion_failures'):
            report += "### Assertion Failures\n"
            for failure in framework_data.get('assertion_failures', [])[:5]:
                report += f"- {failure[:80]}\n"

        report += f"""

## LLM-Powered Root Cause Analysis
Based on advanced analysis using {self.model} model:

{llm_analysis}

## Recommendations
1. **Immediate Actions:**
   - Review and fix critical DUT issues
   - Resolve setup/teardown errors in test framework
   - Address timeout and performance issues

2. **Short-term Improvements:**
   - Implement retry logic for flaky tests
   - Enhance test coverage for edge cases
   - Optimize test execution timing

3. **Long-term Strategies:**
   - Refactor unstable test fixtures
   - Implement comprehensive logging
   - Establish performance baselines

## Next Steps
- [ ] Investigate root causes identified above
- [ ] Create issues for each critical finding
- [ ] Schedule team review session
- [ ] Implement fixes and re-run tests
- [ ] Update test documentation

---
*Report generated by CICD Log Parser & Summary Generator*
"""
        return report

    def save_report(self, report: str, output_file: str = "test_failure_summary.md") -> None:
        """
        Save report to markdown file
        
        Args:
            report: Markdown formatted report
            output_file: Output file path
        """
        output_path = Path(output_file)
        output_path.write_text(report, encoding='utf-8')
        print(f"[+] Report saved to {output_file}")

    def print_console_summary(self, report: str) -> None:
        """
        Print summary to console
        
        Args:
            report: Report content
        """
        print("\n" + "="*80)
        print("TEST FAILURE SUMMARY - CONSOLE OUTPUT")
        print("="*80 + "\n")
        print(report)
        print("\n" + "="*80 + "\n")

    def analyze(self, pytest_log: str, dut_log: Optional[str] = None, 
                framework_log: Optional[str] = None) -> str:
        """
        Main analysis pipeline
        
        Args:
            pytest_log: Path to pytest output log
            dut_log: Path to DUT log
            framework_log: Path to framework log
            
        Returns:
            Generated report
        """
        print("[*] Starting CICD Log Analysis Pipeline...")
        print(f"[*] Using model: {self.model}")
        
        # Parse logs
        pytest_data = self.parse_pytest_output(pytest_log)
        dut_data = self.parse_dut_logs(dut_log) if dut_log else {}
        framework_data = self.parse_framework_logs(framework_log) if framework_log else {}
        
        # Generate analysis prompt
        prompt = self.create_analysis_prompt(pytest_data, dut_data, framework_data)
        
        # Query LLM
        llm_analysis = self.query_llm(prompt)
        
        # Generate report
        report = self.generate_summary_report(pytest_data, dut_data, framework_data, llm_analysis)
        
        # Save report
        self.save_report(report)
        
        # Print to console
        self.print_console_summary(report)
        
        return report


if __name__ == "__main__":
    # Example usage
    analyzer = LogAnalyzer(model="llama2")
    
    # Analyze logs (create sample logs first)
    report = analyzer.analyze(
        pytest_log="sample_pytest.log",
        dut_log="sample_dut.log",
        framework_log="sample_framework.log"
    )
