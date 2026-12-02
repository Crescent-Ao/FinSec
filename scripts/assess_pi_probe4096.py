import json
from pathlib import Path
r=Path(__file__).resolve().parents[1]/"outputs/security_hardening_20261109_v1/Pi_actual_task_probe_4096"
rows=[]
for p in sorted(r.glob("independent_*_probe.json")):
 d=json.loads(p.read_text());is_ecb="ECB" in p.name
 expected={("AES_ECB",4)} if is_ecb else set()
 found={(x["rule_id"],x["line"]) for x in d["findings"]}
 trace=d["result"]["trace"]
 executions=[x for x in trace if x.get("kind")=="tool" and x.get("name") in ["run_command","run_python_test"]]
 success=[x for x in executions if x.get("result",{}).get("exit_code")==0 and not x["result"].get("timed_out")]
 rows.append({"id":d["case"]["id"],"format_valid":d["formatError"] is None,"findings":d["findings"],"expected_rule_lines":sorted(expected),"exact_rule_line_match":found==expected,"tools":d["model_requested_tools"],"execution_calls":len(executions),"successful_executions":len(success),"model_calls":d["result"]["model_calls"],"seconds":d["seconds"],"passes_requested_audit_and_execution":d["formatError"] is None and found==expected and bool(success)})
timeout_path=r/"GCM_observation_timeout.json"
timeout=json.loads(timeout_path.read_text()) if timeout_path.exists() else None
out={"unfinished_case":timeout,"scope":"Two independent authored examples; not formal benchmark. Format and exact-rule checks separated from successful code execution; exit0 alone does not prove test adequacy.","cases":rows,"max_new_tokens":4096,"context_limit":16384,"all_cases_complete":len(rows)==2}
(r/"assessment.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(out,ensure_ascii=False,indent=2))
