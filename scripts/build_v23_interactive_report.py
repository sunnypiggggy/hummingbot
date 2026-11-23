"""Build the standalone v23/v22 historical comparison from reconciled research ledgers."""
import argparse
from html import escape
import json
from pathlib import Path
import re

from plotly.offline import get_plotlyjs

from v23_interactive_report_data import BTC_ONLY_STUDY, PERSISTENCE_STUDY, STUDY, build_envelope, decoder_js


HERE = Path(__file__).resolve().parent
TARGET = STUDY / "interactive_report.html"
BTC_ONLY_TARGET = BTC_ONLY_STUDY / "interactive_report.html"
CONFIRMED_TARGET = BTC_ONLY_STUDY / "exit_confirmation/interactive_report.html"


def script(text):
    return "<script>" + re.sub(r"</script", r"<\\/script", text, flags=re.IGNORECASE) + "</script>"


def build(target, *, btc_only=False, exit_confirmation=False, persistence=None, liquidation=None):
    template = (HERE / "v23_interactive_report.html").read_text(encoding="utf8")
    envelope = build_envelope(btc_only=btc_only, exit_confirmation=exit_confirmation, persistence=persistence,
                              liquidation=liquidation)
    payload = json.dumps(envelope, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    if liquidation:
        release = envelope["meta"]["provenance"]["deployedReleaseSHA256"][:12]
        copy = {
            "TITLE": "v22 与 v23 清仓版 · 360 天回测",
            "INTRO": "使用 OCI 已启用的 BTC v23 清仓规则回放 Grid 和 DCA。两版权益共用时间轴，保护带上的标记可定位模拟清仓和恢复。",
            "ETH_NOTE": "ETH 使用 v22 模型。图上保留两版账本各自的清仓和恢复，组合风控及资金状态可能改变执行时间。",
            "POLICY": "v23 使用 BTC-FDUSD 的闭合小时行情。有效信号触发后，Grid 与 DCA 按各自的机器人归属库存执行模拟清仓。"
                      "原有 v22 风控、组合风控和恢复条件继续适用。",
            "CONTEXT": f"OCI v23 发布版本 {release}。标记来自 360 天回放账本。空心向下三角表示核验时仅剩不可交易余量。"
                       "恢复标记使用账本实际重新启用的时点，保护带结束后仍可能处于冷却或等待状态。",
        }
        template = template.replace("10/13 复盘</button>", "10 月断档</button>")
    elif persistence:
        case = envelope["meta"]["candidate"]
        covered, total = case["covered_october_gap_hours"], case["prior_october_gap_hours"]
        assessment = "达到设定的历史收益和回撤门槛" if case["history_passed"] else "历史收益和回撤未全部达标"
        if "peak_drawdown_pct" in case:
            policy = (f"BTC 收盘跌破前 20 小时低点，且距过去 14 天高点下跌至少 {case['peak_drawdown_pct']}%，"
                      f"同时价格低于 168 小时均线、风险分数达到校准期前 {100 - int(case['entry'][1:])}% 的门槛时暂停买入。")
            if "max_weekly_return_pct" in case:
                policy += (f"触发还要求近 7 天涨幅不高于 {case['max_weekly_return_pct']}%，"
                           f"且从近 72 小时低点的反弹至多 {case['max_rebound_pct']}%。")
            policy += (f"最近一次符合条件的破位距今满 {case['max_hours_since_confirmed_break']} 小时，"
                       "或满足恢复条件时，结束这项新增保护。")
        else:
            policy = f"BTC 价格走弱且模型连续 {case['entry_hours']} 小时达到门槛时暂停买入。"
        policy += (f"常规恢复要求连续 {case['recovery_hours']} 小时站上上行的 96 小时均线，"
                   "同时模型分数处于当期校准的较低范围。")
        if "fast_rebound_pct" in case:
            policy += (f"强反弹时，连续 {case['fast_recovery_hours']} 小时站上 48 小时均线、"
                       f"较前 72 小时低点反弹至少 {case['fast_rebound_pct']}%，且模型分数回落，可提前恢复。")
        grid_profile = case.get("grid_history_profile")
        if grid_profile:
            admission = f"Grid 首次停买还要求最近 24 个收盘小时中至少 {grid_profile['score_hours']} 个达到风险分数门槛。"
            if "lower_high_pct" in grid_profile:
                admission += (f"已有真实破位时，近三天最高价较此前三天下移至少 {grid_profile['lower_high_pct']}%，"
                              f"且按小时收益计算的 24 小时波动率不超过 {grid_profile['max_vol_pct']}%，也可以开始停买。")
            policy += admission + "保护开启后，新的合格破位可以续期。v23 暂停 BTC 买入与补仓，卖出继续由既有风控管理。"
            assessment = "Grid 通过历史净收益和回撤门槛" if case["history_passed"] else "Grid 未通过历史净收益和回撤门槛"
        else:
            policy += "Grid 的模拟卖出还需通过原来的连续 4 小时破位确认，DCA 只暂停加仓。"
        copy = {
            "TITLE": "v22 与 BTC v23 弱势保护 · 360 天回测",
            "INTRO": (f"Grid 的新版停买规则覆盖 10 月旧版空档中的 {covered:g} / {total:g} 小时。{assessment}。"
                      if grid_profile else f"BTC v23 重训后覆盖 10 月旧版空档中的 {covered:g} / {total:g} 小时。{assessment}。"),
            "ETH_NOTE": "ETH 的模型和信号沿用 v22。组合权益随 BTC 的入场和持仓变化。",
            "POLICY": policy,
            "CONTEXT": ("10 月、11 月各用月初冻结的新权重。训练和新保护的输入均为 BTC-FDUSD 的已收盘行情。"
                        "保护参数在复盘已知事件后筛选，报告的历史指标也来自这段已知数据。"),
        }
        if grid_profile:
            copy["CONTEXT"] += " Grid 的历史验收截至台北时间 2026 年 10 月 23 日 17:00。DCA 使用上一版已复核的回测账本。"
        template = template.replace("10/13 复盘</button>", "10 月断档</button>")
    elif exit_confirmation:
        hours = envelope["meta"]["confirmationHours"]
        copy = {
            "TITLE": "v22 与 BTC v23 确认退出 · 360 天回测",
            "INTRO": f"离线研究回放。Grid 首次破位先停买，随后连续 {hours} 个小时收在支撑下才模拟卖出。",
            "ETH_NOTE": "ETH 的模型分数和保护沿用 v22。两条权益曲线来自加入 BTC 保护前后的模拟账本。",
            "POLICY": f"首次破位时固定前 20 个小时的最低价。接下来连续 {hours} 个小时收盘低于该价才确认退出，"
                      "收回该价即重新计数。停买、退出和恢复用已收盘的 BTC-FDUSD 行情，动作最早五分钟后执行。DCA 沿用停买。",
            "CONTEXT": "10 月 13 日 10:00 收盘重新站上支撑，未触发这次新增退出。11 月 9 日 10:05 确认后模拟卖出。"
                       "Grid 两档滑点的全年结果均改善，7–10 月部分历史指标仍未达标。",
        }
    elif btc_only:
        copy = {
            "TITLE": "v22 与 BTC 独立版 v23 · 360 天回测",
            "INTRO": "离线研究回放。v23 只看 BTC，Grid 退出归属 BTC，DCA 暂停加仓。历史验收未通过。",
            "ETH_NOTE": "ETH 的模型分数和保护沿用 v22。两条权益曲线来自加入 BTC 保护前后的模拟账本。",
            "POLICY": "BTC v23 只读取 BTC-FDUSD 的已收盘行情。模型连续两小时判弱，且价格跌破此前 20 小时低点后进入保护。",
            "CONTEXT": "11 月使用 11 月 1 日冻结的模型和阈值。11 月 9 日 06:05 开启的一次新增保护持续覆盖两段主跌。历史与滑点验收见本目录的回测报告。",
        }
    else:
        copy = {
            "TITLE": "v22 与 v23 · 360 天风控回测",
            "INTRO": "研究候选的事后回放。11 月前交易与 v22 一致，11 月 6 日的一次新增退出覆盖两段主跌。",
            "ETH_NOTE": "ETH 的 v23 分数仅用于研究。候选方案中的 ETH 交易沿用原生 v22 风控。",
            "POLICY": "v22 使用当时适用的签名周模型及阈值。v23 漏报补充规则只对 BTC 增加保护。ETH 的 v23 研究分数与交易分开呈现。",
            "CONTEXT": "v23 的接管规则在检查历史回放后确定。11 月两段主跌属于同一次新增保护。完整收益、费用与成交以本报告内的回放账本为据。",
        }
    copy["CANDIDATE"] = envelope["meta"]["candidateLabel"]
    for marker, content in copy.items():
        template = template.replace(f"<!--{marker}-->", escape(content))
    parts = {
        "<!--PLOTLY-->": script(get_plotlyjs()),
        "<!--PAYLOAD-->": '<script id="report-data" type="application/json">' + payload.replace("<", "\\u003c") + "</script>",
        "<!--APP-->": script(decoder_js() + "\n" + (HERE / "v23_interactive_report.js").read_text(encoding="utf8")),
    }
    for marker, content in parts.items():
        if template.count(marker) != 1:
            raise ValueError(f"Missing or duplicate template insertion point {marker}")
        template = template.replace(marker, content)
    temp = target.with_suffix(".html.pending")
    try:
        temp.write_text(template, encoding="utf8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{target} ({target.stat().st_size / 1024**2:.1f} MiB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--btc-only", action="store_true", help="Use the independent BTC model and support-break replay")
    studies.add_argument("--exit-confirmation", action="store_true", help="Use the BTC-only pause and confirmed-exit replay")
    studies.add_argument("--persistence", type=Path, help="Use the specified BTC-only persistence replay")
    studies.add_argument("--liquidation", type=Path, help="Use the liquidation books for the deployed BTC v23 release")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = args.output or (PERSISTENCE_STUDY / "interactive_report.html" if args.persistence or args.liquidation else
                             CONFIRMED_TARGET if args.exit_confirmation else BTC_ONLY_TARGET if args.btc_only else TARGET)
    build(target, btc_only=args.btc_only, exit_confirmation=args.exit_confirmation, persistence=args.persistence,
          liquidation=args.liquidation)


if __name__ == "__main__":
    main()
