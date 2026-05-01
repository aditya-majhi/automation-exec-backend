from ast import pattern
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import datetime as dt
from decimal import Decimal
from typing import Dict, Any, List
import re
import logging

import pandas as pd
from flask import Flask, jsonify, request, send_file
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_ENABLED = bool(GEMINI_API_KEY)

if GEMINI_ENABLED:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel(model_name=GEMINI_MODEL)
    except Exception:
        GEMINI_ENABLED = False
        _gemini_model = None
else:
    _gemini_model = None

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
    force=True,
)

EXECUTIONS: Dict[str, Dict[str, Any]] = {}
EXEC_LOCK = threading.Lock()

INTERNAL_TOKEN = os.getenv("PY_EXECUTION_INTERNAL_TOKEN", "").strip()
DEFAULT_TIMEOUT = int(os.getenv("PY_EXEC_TIMEOUT_SEC", "300"))


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@app.before_request
def _internal_auth_guard():
    if request.path == "/health":
        return None
    if not INTERNAL_TOKEN:
        return jsonify({"success": False, "message": "Internal token not configured"}), 500
    incoming = request.headers.get("x-internal-token", "")
    if incoming != INTERNAL_TOKEN:
        return jsonify({"success": False, "message": "Unauthorized"}), 401
    return None


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    # Pandas missing values: NaN, NaT, etc.
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    # Datetime-like values are not always JSON serializable.
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()

    # Numeric wrapper type.
    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    # Handle nested structures.
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            if k is None:
                continue
            out[str(k)] = _normalize_value(v)
        return out

    if isinstance(value, (list, tuple, set)):
        return [_normalize_value(v) for v in value]

    # Numpy scalar fallback (int64, float64, bool_, etc.)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _normalize_value(item())
        except Exception:
            pass

    return value

def _inject_runtime_row(script_text: str, row_data: Dict[str, Any]) -> str:
    out = (script_text or "").replace("\n", "\n")
    # row_data is already sanitized before calling this.
    row_literal = repr(row_data)

    runtime_block = (
        "    global Row\n"
        f"    Row = {row_literal}\n"
    )

    # Insert right after: def test_recording(self):
    pattern = r"(^\s*def\s+test_recording\s*\(\s*self\s*\)\s*:\s*$)"
    if re.search(pattern, out, flags=re.MULTILINE):
        out = re.sub(
            pattern,
            lambda m: m.group(1) + "\n" + runtime_block,
            out,
            count=1,
            flags=re.MULTILINE,
        )
    else:
        # Fallback if function signature is different
        out = runtime_block + "\n" + out

    return out

def _sanitize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in row.items():
        if k is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        clean[key] = _normalize_value(v)
    return clean


def _to_py_literal(value: Any) -> str:
    if value is None:
        return '""'
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, dict)):
        return repr(value)
    return repr(str(value))

def inject_data_into_script(base_script: str, row_data: Dict[str, Any]) -> str:
    script = (base_script or "").replace("\\n", "\n")
    out = script

    for key, val in row_data.items():
        literal = _to_py_literal(val)
        k = re.escape(str(key))

        patterns = [
            r'Row\[\s*"' + k + r'"\s*\]',
            r"Row\[\s*'" + k + r"'\s*\]",
            r'Row\.get\(\s*"' + k + r'"\s*\)',
            r"Row\.get\(\s*'" + k + r"'\s*\)",
            r'Row\.get\(\s*"' + k + r'"\s*,\s*""\s*\)',
            r"Row\.get\(\s*'" + k + r"'\s*,\s*''\s*\)",
        ]

        for p in patterns:
            out = re.sub(p, literal, out)

    return out


def _ensure_headless(script: str) -> str:
    out = script
    if "FirefoxOptions()" in out and '--headless' not in out and '"--headless"' not in out:
        binary_path = os.environ.get("FIREFOX_BINARY_PATH", "")
        binary_line = f'\n    options.binary_location = r"{binary_path}"' if binary_path else ""
        out = out.replace(
            "options = FirefoxOptions()",
            f'options = FirefoxOptions()\n    options.add_argument("--headless")\n    options.add_argument("--width=1366")\n    options.add_argument("--height=768"){binary_line}',
        )
    return out

def _log_final_script(final_content: str, marker: str = "") -> None:
    banner = "=" * 80
    label = "FINAL EXECUTED SCRIPT"
    if marker:
        label = f"{label} | {marker}"
    msg = f"\n{banner}\n{label}\n{banner}\n{final_content}\n{banner}\n"
    app.logger.info(msg)

def execute_test_locally(
    base_script: str,
    row_data: Dict[str, Any],
    timeout_sec: int = DEFAULT_TIMEOUT,
    marker: str = "",
) -> Dict[str, Any]:
    clean_row = _sanitize_row(row_data)
    # 1) Runtime script: keep Row-based logic, define Row explicitly
    runtime_content = _ensure_headless(_inject_runtime_row(base_script, clean_row))

    # 2) Log preview: replace Row[...] with concrete literals for readability
    try:
        preview_content = _ensure_headless(inject_data_into_script(base_script, clean_row))
    except Exception as e:
        preview_content = f"# Preview generation failed: {e}\n" + runtime_content

    _log_final_script(preview_content, f"{marker} | injected-preview")
    _log_final_script(runtime_content, f"{marker} | runtime-row-script")

    with tempfile.TemporaryDirectory(prefix="exec_py_") as tmp_dir:
        file_name = f"temp_run_{int(time.time() * 1000)}.py"
        full_path = os.path.join(tmp_dir, file_name)

        with open(full_path, "w", encoding="utf-8") as f:
            f.write(runtime_content)

        try: 
            process = subprocess.run(
                [sys.executable, "-m", "pytest", file_name, "-s"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=tmp_dir,
                timeout=timeout_sec,
            )
            return {
                "success": process.returncode == 0,
                "stdout": process.stdout,
                "stderr": process.stderr,
                "returnCode": process.returncode,
                "injectedPreview": preview_content[-3000:],
                "runtimeScript": runtime_content[-3000:],
}
        except subprocess.TimeoutExpired as e:
            return {"success": False, "stdout": e.stdout or "", "stderr": f"Execution timeout after {timeout_sec}s", "returnCode": -1}
        except Exception as e:
            return {"success": False, "stdout": "", "stderr": str(e), "returnCode": -2}

def _generate_ai_summary_fallback(results_list: List[Dict[str, Any]]) -> str:
    total = len(results_list)
    passed = sum(1 for r in results_list if r.get("Status") == "PASS")
    failed = total - passed
    return (
        f"Execution Overview:\n"
        f"- Total: {total}\n"
        f"- Passed: {passed}\n"
        f"- Failed: {failed}\n\n"
        f"Recommended Actions:\n"
        f"- Review failed logs and locator stability.\n"
        f"- Re-run failed rows with verbose logging."
    )


def _generate_ai_summary(results_list: List[Dict[str, Any]]) -> str:
    if not results_list:
        return "No execution data available for summary."

    if not GEMINI_ENABLED or _gemini_model is None:
        return _generate_ai_summary_fallback(results_list)

    report_data = []
    for idx, item in enumerate(results_list, start=1):
        block = [
            f"--- Result {idx} ---",
            f"Test Case: {item.get('Test Case', '-')}",
            f"Status: {item.get('Status', '-')}",
            f"Input Data: {json.dumps(item.get('Data', {}), ensure_ascii=False)}",
        ]
        script_snippet = str(item.get("InjectedScript", "") or "")
        if script_snippet:
            block.append(f"Injected Script Snippet: {script_snippet[-1200:]}")
        if item.get("Status") == "FAIL":
            log_text = str(item.get("Log", ""))
            block.append(f"Error Snippet: {log_text[-1200:]}")
        report_data.append("\n".join(block))

    system_prompt = (
        "You are an expert QA Automation Lead. "
        "Analyze execution results and produce concise, actionable summary."
    )

    user_prompt = (
        "Please analyze the following execution batch results:\n\n"
        + "\n\n".join(report_data)
        + """\n\nFormat your response with:
        - Execution Overview: (Total pass/fail and overall health)
        - Key Failure Patterns: (Identify if specific data or variables caused multiple failures)
        - Recommended Actions: (Technical suggestions for the Automation Testing User)"""
    )

    print("=== AI SUMMARY PROMPT ===")
    print(user_prompt)

    try:
        chat = _gemini_model.start_chat()
        response = chat.send_message([{"text": system_prompt + "\n\n" + user_prompt}])
        return response.candidates[0].content.parts[0].text
    except Exception:
        return _generate_ai_summary_fallback(results_list)


def _run_execution_job(execution_id: str, payload: Dict[str, Any]) -> None:
    with EXEC_LOCK:
        EXECUTIONS[execution_id]["status"] = "running"
        EXECUTIONS[execution_id]["startedAt"] = _now_iso()
        EXECUTIONS[execution_id]["progress"] = {
            "currentTestCaseId": None,
            "currentTestCaseName": None,
            "currentRow": 0,
            "totalRowsInCase": 0,
        }

    try:
        test_cases = payload.get("testCases", [])
        with EXEC_LOCK:
            EXECUTIONS[execution_id]["caseProgress"] = [
                {
                    "testCaseId": str(tc.get("testCaseId") or ""),
                    "name": str(tc.get("name") or f"testcase-{tc.get('testCaseId')}"),
                    "status": "queued",
                    "currentRow": 0,
                    "totalRows": len(tc.get("rows", []) or []),
                    "passCount": 0,
                    "failCount": 0,
                    "startedAt": None,
                    "completedAt": None,
                }
                for tc in test_cases
            ]
        timeout_sec = int(payload.get("runConfig", {}).get("timeoutSec", DEFAULT_TIMEOUT))

        all_results_for_ai = []
        case_results = []

        for tc in test_cases:
            tc_id = tc.get("testCaseId")
            tc_name = tc.get("name", f"testcase-{tc_id}")
            final_script = tc.get("finalScript", "")
            rows = tc.get("rows", [])

            with EXEC_LOCK:
                for cp in EXECUTIONS[execution_id].get("caseProgress", []):
                    if cp.get("testCaseId") == tc_id:
                        cp["status"] = "running"
                        cp["startedAt"] = _now_iso()
                        cp["currentRow"] = 0
                        cp["totalRows"] = len(rows)
                        break

            file_fallbacks = tc.get("fileFallbacks", {}) or {}
            if not isinstance(file_fallbacks, dict):
                file_fallbacks = {}

            per_row = []
            for i, row in enumerate(rows):
                with EXEC_LOCK:
                    EXECUTIONS[execution_id]["progress"] = {
                        "currentTestCaseId": tc_id,
                        "currentTestCaseName": tc_name,
                        "currentRow": i + 1,
                        "totalRowsInCase": len(rows),
                    }

                with EXEC_LOCK:
                    for cp in EXECUTIONS[execution_id].get("caseProgress", []):
                        if cp.get("testCaseId") == tc_id:
                            cp["currentRow"] = i + 1
                            cp["totalRows"] = len(rows)
                            break

                clean_row = _sanitize_row(row)

                # 3.2: Fill only empty Excel values from file fallback map
                for k, v in file_fallbacks.items():
                    key = str(k).strip()
                    if not key:
                        continue
                    existing = clean_row.get(key)
                    if existing is None or str(existing).strip() == "":
                        clean_row[key] = v

                res = execute_test_locally(
                    final_script,
                    clean_row,
                    timeout_sec=timeout_sec,
                    marker=f"executionId={execution_id} | testCase={tc_name} | row={i + 1}",
                )
                status = "PASS" if res["success"] else "FAIL"

                row_result = {
                    "rowNumber": i + 1,
                    "status": status,
                    "stdout": res.get("stdout", ""),
                    "stderr": res.get("stderr", ""),
                    "inputData": clean_row,
                }
                per_row.append(row_result)

                all_results_for_ai.append({
                    "Test Case": tc_name,
                    "Status": status,
                    "Data": clean_row,
                    "Log": res.get("stdout", ""),
                    "InjectedScript": res.get("injectedPreview", ""),
                })

            case_results.append({
                "testCaseId": tc_id,
                "name": tc_name,
                "rows": per_row,
                "passCount": sum(1 for r in per_row if r["status"] == "PASS"),
                "failCount": sum(1 for r in per_row if r["status"] == "FAIL"),
            })

            with EXEC_LOCK:
                for cp in EXECUTIONS[execution_id].get("caseProgress", []):
                    if cp.get("testCaseId") == tc_id:
                        cp["status"] = "completed"
                        cp["completedAt"] = _now_iso()
                        cp["passCount"] = sum(1 for r in per_row if r["status"] == "PASS")
                        cp["failCount"] = sum(1 for r in per_row if r["status"] == "FAIL")
                        cp["currentRow"] = len(rows)
                        cp["totalRows"] = len(rows)
                        break

        summary = _generate_ai_summary(all_results_for_ai)

        with EXEC_LOCK:
            EXECUTIONS[execution_id]["status"] = "completed"
            EXECUTIONS[execution_id]["completedAt"] = _now_iso()
            EXECUTIONS[execution_id]["progress"] = None
            EXECUTIONS[execution_id]["result"] = {
                "cases": case_results,
                "summary": summary,
                "totalCases": len(case_results),
                "totalRows": sum(len(c["rows"]) for c in case_results),
                "totalPass": sum(c["passCount"] for c in case_results),
                "totalFail": sum(c["failCount"] for c in case_results),
            }
    except Exception:
        with EXEC_LOCK:
            EXECUTIONS[execution_id]["status"] = "failed"
            EXECUTIONS[execution_id]["completedAt"] = _now_iso()
            EXECUTIONS[execution_id]["progress"] = None
            EXECUTIONS[execution_id]["error"] = traceback.format_exc()

        with EXEC_LOCK:
            for cp in EXECUTIONS[execution_id].get("caseProgress", []):
                if cp.get("status") == "running":
                    cp["status"] = "failed"
                    cp["completedAt"] = _now_iso()

@app.get("/health")
def health():
    return jsonify({"ok": True, "service": "python-execution", "time": _now_iso()}), 200


@app.post("/v1/templates/generate/<test_case_id>")
def generate_template(test_case_id: str):
    data = request.get_json(silent=True) or {}
    test_case = data.get("testCase")

    if not test_case:
        return jsonify({"error": "testCase is required"}), 400

    tc_name = str(test_case.get("name") or "testcase").strip()
    recorded = test_case.get("recordedVars") or []
    source = test_case.get("sourceVars") or []
    recorded_clean = [x for x in recorded if x]
    source_clean = [x for x in source if x]

    if recorded_clean and source_clean:
        columns = recorded_clean + [" "] + source_clean
    else:
        columns = recorded_clean or source_clean

    df = pd.DataFrame(columns=columns)

    xbuf = io.BytesIO()
    with pd.ExcelWriter(xbuf, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="TestData")

    xbuf.seek(0)

    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tc_name)

    return send_file(
        xbuf,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=f"{safe_name}.xlsx",
    )


@app.route("/v1/executions/start", methods=["POST"])
def start_execution():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"success": False, "message": "At least one Excel file is required"}), 400

    raw_execution_id = (request.form.get("executionId") or "").strip()
    execution_id = raw_execution_id or f"exec_{int(time.time())}"

    try:
        test_cases_meta = json.loads(request.form.get("testCases", "[]"))
        run_config = json.loads(request.form.get("runConfig", "{}"))
    except json.JSONDecodeError as e:
        return jsonify({"success": False, "message": f"Invalid JSON in form fields: {str(e)}"}), 400

    file_test_case_ids = request.form.getlist("fileTestCaseIds")

    if not isinstance(test_cases_meta, list) or not test_cases_meta:
        return jsonify({"success": False, "message": "testCases is required"}), 400

    if len(file_test_case_ids) != len(files):
        return jsonify({"success": False, "message": "files and fileTestCaseIds count mismatch"}), 400

    meta_by_id = {}
    for tc in test_cases_meta:
        tc_id = str(tc.get("testCaseId", "")).strip()
        if tc_id:
            meta_by_id[tc_id] = tc

    test_cases = []
    for i, file in enumerate(files):
        tc_id = str(file_test_case_ids[i]).strip()
        if not tc_id:
            return jsonify({"success": False, "message": "Empty testCaseId in fileTestCaseIds"}), 400

        tc_meta = meta_by_id.get(tc_id)
        if not tc_meta:
            return jsonify({"success": False, "message": f"Unknown testCaseId in file mapping: {tc_id}"}), 400

        try:
            df = pd.read_excel(file)
            df = df.astype(object).fillna("")
            rows = df.to_dict(orient="records")
            # Log extracted Excel data for this test case (trimmed preview)
            app.logger.info(
                "Excel extracted | testCaseId=%s | file=%s | rows=%d | columns=%s | preview=%s",
                tc_id,
                getattr(file, "filename", "unknown"),
                len(rows),
                list(df.columns),
                json.dumps(rows[:3], ensure_ascii=False, default=str),  # first 3 rows preview
            )
        except Exception as e:
            return jsonify({
                "success": False,
                "message": f"Failed to read Excel for testCaseId {tc_id}: {str(e)}",
            }), 400

        test_cases.append({
            "testCaseId": tc_meta["testCaseId"],
            "name": tc_meta["name"],
            "finalScript": tc_meta["finalScript"],
            "rows": rows,
        })

    payload = {
        "executionId": execution_id,
        "runConfig": run_config or {"timeoutSec": DEFAULT_TIMEOUT},
        "testCases": test_cases,
    }

    with EXEC_LOCK:
        if execution_id in EXECUTIONS and EXECUTIONS[execution_id]["status"] in {"queued", "running"}:
            return jsonify({"success": False, "message": "Execution already running"}), 409

        EXECUTIONS[execution_id] = {
            "executionId": execution_id,
            "status": "queued",
            "createdAt": _now_iso(),
            "result": None,
            "error": None,
            "caseProgress": [
                {
                    "testCaseId": str(tc.get("testCaseId", "")),
                    "name": str(tc.get("name") or f"testcase-{tc.get('testCaseId')}"),
                    "status": "queued",
                    "currentRow": 0,
                    "totalRows": 0,  # exact row count set when job starts
                    "passCount": 0,
                    "failCount": 0,
                    "startedAt": None,
                    "completedAt": None,
                }
                for tc in test_cases
            ],       
        }

    thread = threading.Thread(
        target=_run_execution_job,
        args=(execution_id, payload),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "success": True,
        "data": {
            "executionId": execution_id,
            "status": "queued",
        },
    }), 202


@app.get("/v1/executions/<execution_id>")
def get_execution(execution_id: str):
    with EXEC_LOCK:
        state = EXECUTIONS.get(execution_id)

    if not state:
        return jsonify({"success": False, "message": "Execution not found"}), 404

    return jsonify({"success": True, "data": state}), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5055"))
    app.run(host="0.0.0.0", port=port, debug=False)