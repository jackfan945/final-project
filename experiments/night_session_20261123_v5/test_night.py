"""Synthetic correctness/leakage tests; fixtures are NOT market observations."""
import csv
import io
import math
import tempfile
import unittest
import zipfile
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import night_data as data
import night_v5 as model


def night(d="2026-11-13", contract="202611", close="102"):
    return data.normalized(d, contract, "100", "110", "90", close, "500", "SYNTHETIC_TEST_ONLY")


def synthetic_training():
    rows, nights = [], {}
    for i in range(260):
        dt = (date(2024, 1, 1)+timedelta(days=i)).isoformat()
        nights[dt] = night(dt, dt[:4]+dt[5:7], str(100+math.sin(i)))
        for s in ("1000", "2000"):
            x = [math.sin(i+j)/(j+1)+(0.1 if s == "1000" else -0.1) for j in range(26)]
            rows.append((s, dt, x, 0.01*math.cos(i)+(0.002 if s == "1000" else -0.002)))
    return rows, nights


class NightTests(unittest.TestCase):
    def test_date_attribution_is_not_shifted(self):
        row = night("2026-11-23", "202612")  # Friday night may be attributed to Monday.
        self.assertAlmostEqual(data.feature_values(row, "2026-11-23")[0], 0.02)
        with self.assertRaises(ValueError): data.feature_values(row, "2026-11-24")

    def test_timestamp_and_target_gate(self):
        row = night(); row["available_at"] = "2026-11-13T08:31:00+08:00"
        with self.assertRaises(ValueError): data.feature_values(row, "2026-11-13")
        row["available_at"] = "2026-11-13T07:00:00"
        with self.assertRaises(ValueError): data.validate(row)

    def test_roll_is_within_one_contract(self):
        near = night(); far = night(contract="202612", close="109")
        selected = data.front_contracts([far, near])["2026-11-13"]
        self.assertEqual(selected["contract"], "202611")
        self.assertAlmostEqual(data.feature_values(selected, "2026-11-13")[0], .02)

    def test_conflicting_snapshot_rejected(self):
        with self.assertRaises(ValueError): data.front_contracts([night(), night(close="103")])

    def test_official_csv_night_filter_and_invalid_price(self):
        text = "交易日期,契約,到期月份(週別),開盤價,最高價,最低價,收盤價,成交量,交易時段\n"
        text += "2026/11/13,TX,202611,100,110,90,102,500,盤後\n"
        text += "2026/11/13,TX,202611,100,200,90,180,700,一般\n"
        text += "2026/11/13,MTX,202611,100,110,90,103,500,盤後\n"
        text += "2026/11/13,TX,202611/202612,1,2,1,2,5,盤後\n"
        text += "2026/11/13,TX,202612,-1,-1,-1,-1,0,盤後\n"
        rows, bad = data.csv_rows(text.encode("cp950"), "SYNTHETIC_CSV")
        self.assertEqual(len(rows), 1); self.assertEqual(len(bad), 1)
        self.assertEqual(rows[0]["trading_date"], "2026-11-13")

    def test_report_parses_volume_and_rejects_fallback_date(self):
        text = "<div>日期：2026/11/13</div><p>2026/11/12 15:00~次日05:00 盤後交易時段行情表</p>"
        text += "<table><tr>"+"".join("<td>"+v+"</td>" for v in
                ["TX", "202611", "100", "110", "90", "102", "2", "2%", "500", "-", "-"])+"</tr></table>"
        rows = data.parse_report(text, "2026-11-13", "SYNTHETIC_HTML")
        self.assertEqual(rows[0]["volume"], 500.0)
        with self.assertRaises(ValueError): data.parse_report(text, "2026-11-12", "BAD")
        with self.assertRaises(ValueError): data.parse_report(text.replace("盤後", "一般"), "2026-11-13", "BAD")

    def test_zip_import_and_no_empty_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"raw"; src.mkdir(); out = Path(tmp)/"out"; out.mkdir()
            text = "交易日期,契約,到期月份(週別),開盤價,最高價,最低價,收盤價,成交量,交易時段\n2026/11/13,TX,202611,100,110,90,102,500,盤後\n"
            with zipfile.ZipFile(src/"year.zip", "w") as z: z.writestr("data.csv", text.encode("cp950"))
            data.import_files(SimpleNamespace(input_dir=src, output_dir=out))
            self.assertEqual(len(model.load_nights(out/"night_sessions.csv")), 1)
            with self.assertRaises(ValueError): data.save(out, [], {}, [])

    def test_generalized_market_accumulation_exact_v3(self):
        rows, _ = synthetic_training()
        _, market = model.core.split_rows(rows)
        self.assertEqual(model.sufficient(market), model.core.sufficient(market))

    def test_future_labels_and_insufficient_coverage_rejected(self):
        rows, nights = synthetic_training()
        with self.assertRaises(ValueError): model.fit_pair(rows, "2024-01-01", nights)
        with self.assertRaises(ValueError): model.fit_pair(rows, "2024-12-31", {})
        with self.assertRaises(FileNotFoundError): model.load_nights(Path("does-not-exist.csv"))

    def test_future_nights_cannot_change_historical_fit(self):
        rows, nights = synthetic_training()
        first, _ = model.fit_pair(rows, "2024-12-31", nights)
        nights["2026-11-13"] = night()
        second, _ = model.fit_pair(rows, "2024-12-31", nights)
        self.assertEqual(first, second)
        self.assertEqual(first["v3"]["relative"], first["v5_night"]["relative"])

    def test_zero_night_columns_reproduce_baseline_predictions(self):
        rows, nights = synthetic_training()
        for row in nights.values():
            for k in ("open", "high", "low", "close"): row[k] = "100"
        fitted, _ = model.fit_pair(rows, "2024-12-31", nights)
        target = "2026-11-13"; nights[target] = night()
        for k in ("open", "high", "low", "close"): nights[target][k] = "100"
        panel = [(str(1000+i), target, rows[i % len(rows)][2], None) for i in range(50)]
        ids = {r[0] for r in panel}
        baseline = model.decisions(panel, fitted["v3"], ids)
        candidate = model.decisions(panel, fitted["v5_night"], ids, nights)
        self.assertEqual(baseline, candidate)
        self.assertTrue(10 <= sum(r["prediction"] for r in candidate) <= 40)
        with self.assertRaises(ValueError): model.decisions(panel, fitted["v5_night"], ids, {})

    def test_saved_submission_preserves_template_header_and_refuses_overwrite(self):
        pred = [{"stock_id": str(i), "prediction": int(i < 15)} for i in range(50)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"submission"
            model.save_prediction(out, {}, pred, [str(i) for i in range(50)], "2026-11-13", "id")
            with (out/"submission.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["id", "2026-11-13"])
            self.assertEqual(len(rows), 51)
            with self.assertRaises(FileExistsError):
                model.save_prediction(out, {}, pred, [str(i) for i in range(50)], "2026-11-13")

    def test_incremental_fetch_accepts_target_absent_from_stock_calendar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root/"new"; out.mkdir()
            calendar = root/"stock.csv"
            calendar.write_text("date,etl:adj_open\n2026-11-13,100\n", encoding="utf-8")
            history = root/"history.csv"
            with history.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=data.FIELDS); w.writeheader(); w.writerow(night())
            text = "<p>日期：2026/11/16 盤後交易時段行情表</p><table><tr>"
            text += "".join("<td>"+v+"</td>" for v in
                           ["TX", "202611", "100", "110", "90", "102", "2", "2%", "500", "-"])
            text += "</tr></table>"
            args = SimpleNamespace(calendar=calendar, start="2026-11-16", end="2026-11-16",
                                   target_date="2026-11-16", history_file=history, output_dir=out)
            with patch("night_data.urllib.request.urlopen", return_value=io.BytesIO(text.encode("utf-8"))):
                data.fetch(args)
            self.assertEqual(set(model.load_nights(out/"night_sessions.csv")), {"2026-11-13", "2026-11-16"})


if __name__ == "__main__": unittest.main()
