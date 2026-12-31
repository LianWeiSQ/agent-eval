"""Self-contained gate report. Only static code enters the script and style blocks."""

from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
from html import escape

from .common import canonical_json


_STYLE = """
*{box-sizing:border-box}
body{margin:0 auto;padding:2rem 1rem;max-width:1180px;color:#182d40;background:#f3f6f9;
     font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,section{padding:1.3rem 1.6rem;border:1px solid #d7e1e9;border-radius:12px;background:white;margin-bottom:1rem}
header{background:#142e45;color:white;border:0}
h1,h2,p,ul{margin:.45rem 0}h1{font-size:1.7rem}h2{font-size:1.15rem}
header p{color:#c5daee}small{font-weight:400;font-size:.9rem}
b{display:inline-block;border-radius:5px;padding:0 .5rem;background:#ffe2a3;color:#673a00}
.SHIP{background:#9af1ce;color:#084634}.REJECT{background:#ffc2be;color:#7e191a}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin-top:.8rem;font-size:.9rem}
td,th{text-align:left;padding:.6rem;border-bottom:1px solid #dfe8ef;white-space:nowrap}
th{background:#eff4f8;color:#395670;font-weight:600}
tr:last-child td{border-bottom:0}tr:hover td{background:#f6f9fc}
td:first-child,.config td,header,li{white-space:normal;overflow-wrap:anywhere}
td:first-child{max-width:23rem}.config{table-layout:fixed}
select{font:inherit;padding:.25rem .45rem;color:inherit;border:1px solid #b4c7d7;border-radius:5px;background:white}
label{display:inline-block;margin:.3rem 1rem .2rem 0}
[data-result=regressed] td:nth-child(3){color:#ac282b}
[data-result=improved] td:nth-child(3){color:#006848}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:0 1rem}
main>section{min-width:0}section p,output{font-size:.9rem;color:#50697f}
@media print{body{padding:0;background:white}section{break-inside:avoid}.scroll{overflow:visible}table{font-size:9pt}}
"""

_SCRIPT = """
const split = document.getElementById('split-filter');
const result = document.getElementById('result-filter');
const rows = document.querySelectorAll('#tasks tbody tr');
function filterRows() {
  let shown = 0;
  for (const row of rows) {
    row.hidden = !!((split.value && row.dataset.split !== split.value) ||
                    (result.value && row.dataset.result !== result.value));
    if (!row.hidden) shown++;
  }
  document.getElementById('shown').textContent = shown + ' / ' + rows.length;
}
split.addEventListener('change', filterRows);
result.addEventListener('change', filterRows);
filterRows();
"""


def _text(value) -> str:
    return escape(str(value), quote=True)


def _num(value) -> str:
    return "—" if value is None else f"{value:,.6f}".rstrip("0").rstrip(".")


def _pct(value) -> str:
    return "—" if value is None else f"{value:+.2%}"


def _change(before, after) -> str:
    return _pct(after / before - 1 if before and after is not None else None)


def _row(*cells, attrs="") -> str:
    return f"<tr{attrs}>" + "".join(f"<td>{_text(v)}</td>" for v in cells) + "</tr>"


def _task_row(task: dict) -> str:
    b, c = task["baseline"], task["candidate"]

    def p2p(side):
        return f'{side["p2p_passed"]} / {side["p2p_failed"]} / {side["p2p_ungradable"]}'

    return _row(
        task["task_id"], task["split"], task["result"],
        f'{b["solved"]}/{b["runs"]}', f'{c["solved"]}/{c["runs"]}',
        f"{p2p(b)} → {p2p(c)}", f'{task["tokens_delta"]:+,.2f}', f'{task["duration_delta"]:+.3f}',
        attrs=f' data-split="{_text(task["split"])}" data-result="{_text(task["result"])}"',
    )


def _cost_rows(report: dict) -> str:
    m = report["metrics"]
    rows = []
    for key, name in (("tokens", "总 Token"), ("cost", "总成本")):
        b, c = (report["totals"][a][key] for a in ("baseline", "candidate"))
        rows.append(_row(name, _num(b), _num(c), _change(b, c)))
    b, c = (m[a]["cost_per_solved"] for a in ("baseline", "candidate"))
    rows.append(_row(f'每解成本 ({m["cost_unit"]})', _num(b), _num(c), _pct(m["cost_change_ratio"])))
    return "".join(rows)


def _config_table(report: dict) -> str:
    missing = [a for a, s in report["harness_config_summary"].items() if s is None]
    if missing:
        return f'<p>{_text("、".join(missing))} 未提供 harness_config_summary，无法比较。</p>'
    if not report["config_diff"]:
        return "<p>两份摘要相同。</p>"
    rows = "".join(
        _row(item["key"], *(canonical_json(item[a]) if a in item else "—" for a in ("baseline", "candidate")))
        for item in report["config_diff"]
    )
    return ('<table class="config"><thead><tr><th>键</th><th>基线</th><th>候选</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def render_report(report: dict) -> str:
    run, m = report["run"], report["metrics"]
    decision = _text(report["decision"])
    reasons = "".join(f"<li>{_text(r)}</li>" for r in report["reasons"])
    tasks = "".join(_task_row(t) for t in report["tasks"])
    failures = "".join(
        _row(name, values["count"], f'{values["ratio"]:.2%}')
        for name, values in report["failure_distribution"].items()
    )
    method = report["uncertainty_method"]
    script_hash = b64encode(sha256(_SCRIPT.encode()).digest()).decode()
    interval = (f'{m["config"]["confidence_level"]:.0%} 置信区间'
                if method == "paired_task_bootstrap" else "估计区间")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{script_hash}'">
<title>Agent-Eval · {decision}</title><style>{_STYLE}</style></head>
<body>
<header id="verdict">
<p>AGENT-EVAL · {_text(run["suite"])} · {_text(run["agent"])} · 有效盲测 {_text(m["valid_task_count"])} / {_text(m["task_count"])}</p>
<h1><b class="{decision}">{decision}</b> <small>退出码 {_text(report["exit_code"])}</small></h1>
<p>基线 {_text(run["baseline"])} → 候选 {_text(run["candidate"])}</p>
<ul>{reasons}</ul></header>
<main>
<section id="uncertainty"><h2>不确定性估计</h2>
<p>{_text(method)} · 通过率差 {_pct(m["delta_pass_rate"])}</p>
<p>{interval} [{_pct(m["ci_lower"])}, {_pct(m["ci_upper"])}] · 噪声带 {_pct(m["noise_band"])}</p>
<p>建议追加运行次数 (suggested_additional_runs)　{_text(report["suggested_additional_runs"])}</p>
</section>
<section id="cost"><h2>成本对比</h2>
<p>总量含全部轮次。每解成本 (cost_per_solved) 仅计有效盲测。— 表示缺失或无法计算。</p>
<div class="scroll"><table><thead><tr><th>指标</th><th>基线</th><th>候选</th><th>变化</th></tr></thead>
<tbody>{_cost_rows(report)}</tbody></table></div></section>
</main>
<section id="tasks"><h2>逐题差异</h2>
<p>结果按解题率变化分组。基线与候选列为解出次数 / 轮数。P2P 按通过 / 失败 / 未判分计数。变化量为候选与基线的每轮均值之差。</p>
<label>Split <select id="split-filter"><option value="">全部</option>
<option value="dev">dev</option><option value="holdout">holdout</option></select></label>
<label>结果 <select id="result-filter"><option value="">全部</option>
<option value="improved">improved</option><option value="regressed">regressed</option>
<option value="unchanged">unchanged</option><option value="excluded">excluded</option></select></label>
<output id="shown" aria-live="polite"></output>
<div class="scroll"><table><thead><tr><th>task_id</th><th>split</th><th>结果</th><th>基线</th><th>候选</th>
<th>P2P 基线 → 候选</th><th>Δ Token</th><th>Δ 耗时 (s)</th></tr></thead>
<tbody>{tasks}</tbody></table></div></section>
<section id="attribution"><h2>失败归因分布</h2><p>两臂全部失败试验，含环境失败。</p>
<table><thead><tr><th>类别</th><th>次数</th><th>占比</th></tr></thead><tbody>{failures}</tbody></table></section>
<section id="config"><h2>配置差异 <small>harness_config_summary</small></h2>{_config_table(report)}</section>
<script>{_SCRIPT}</script></body></html>
"""
