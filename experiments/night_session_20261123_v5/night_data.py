"""Import public TAIFEX CSV/ZIP files or fetch TX night reports (stdlib only).

This creates NEW outputs only. Historical availability is an explicit 07:00
Taipei assumption, not a claim that archived publication timestamps exist.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

sys.dont_write_bytecode = True
TAIPEI = timezone(timedelta(hours=8))
REPORT_URL = "https://www.taifex.com.tw/cht/3/futDailyMarketReport"
DOWNLOAD_URL = "https://www.taifex.com.tw/cht/3/dlFutDailyMarketView"
FIELDS = ["trading_date", "contract", "open", "high", "low", "close", "volume",
          "available_at", "availability_basis", "source_file"]
FEATURES = ["tx_night_return", "tx_night_range", "tx_night_close_position"]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def iso_date(value):
    parts = re.split(r"[-/]", value.strip())
    if len(parts) != 3:
        raise ValueError(f"Invalid date: {value!r}")
    year, month, day = map(int, parts)
    if year < 1911:
        year += 1911
    return date(year, month, day).isoformat()


def number(value):
    try:
        n = float(str(value).replace(",", "").strip())
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def validate(row):
    d = date.fromisoformat(row["trading_date"])
    contract = row["contract"]
    if not re.fullmatch(r"\d{6}", contract) or not 1 <= int(contract[4:]) <= 12:
        raise ValueError("Only unadjusted monthly TX contracts are accepted")
    if contract < d.strftime("%Y%m"):
        raise ValueError("Expired monthly contract")
    o, h, l, c, v = (number(row[k]) for k in ("open", "high", "low", "close", "volume"))
    if None in (o, h, l, c, v) or min(o, h, l, c) <= 0 or v <= 0:
        raise ValueError("Missing/nonpositive OHLC or volume")
    if not l <= min(o, c) <= max(o, c) <= h:
        raise ValueError("Inconsistent OHLC")
    stamp = datetime.fromisoformat(row["available_at"])
    if stamp.tzinfo is None:
        raise ValueError("Availability timestamp needs timezone")
    if stamp.astimezone(TAIPEI).date() != d:
        raise ValueError("Conservative availability must be on attributed trading date")
    return row


def normalized(d, contract, o, h, l, c, volume, source):
    return validate(dict(zip(FIELDS, [iso_date(d), contract.strip(), *[number(v) for v in (o, h, l, c, volume)],
        iso_date(d) + "T07:00:00+08:00", "assumed_TAIFEX_public_by_07_Taipei_not_archived", source])))


def feature_values(row, target, cutoff_time="08:30"):
    validate(row)
    if row["trading_date"] != target:
        raise ValueError("Night session must match attributed target date; no shift/forward fill")
    cutoff = datetime.fromisoformat(target + "T" + cutoff_time + ":00+08:00")
    if datetime.fromisoformat(row["available_at"]) > cutoff:
        raise ValueError("Night data was not available before prediction cutoff")
    o, h, l, c = (number(row[k]) for k in ("open", "high", "low", "close"))
    return [c/o-1, h/l-1, 2*(c-l)/(h-l)-1 if h > l else 0.0]


def decode(raw):
    for encoding in ("utf-8-sig", "cp950", "big5"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError("Expected UTF-8 or Big5/CP950 data")


def csv_rows(raw, source):
    text = decode(raw)
    reader = csv.reader(io.StringIO(text))
    header, start = None, None
    for i, row in enumerate(reader):
        candidate = [v.strip().lstrip("\ufeff") for v in row]
        if "交易日期" in candidate or "日期" in candidate:
            header, start = candidate, i
            break
    if header is None:
        raise ValueError(f"{source}: cannot find official CSV header")
    aliases = {"date": ("交易日期", "日期"), "symbol": ("契約", "契約代號"),
               "contract": ("到期月份(週別)", "到期月份", "到期月份（週別）"),
               "open": ("開盤價",), "high": ("最高價",), "low": ("最低價",),
               "close": ("收盤價", "最後成交價"), "volume": ("成交量", "合計成交量"),
               "session": ("交易時段",)}
    indices = {}
    for key, names in aliases.items():
        indices[key] = next((header.index(n) for n in names if n in header), None)
        if indices[key] is None:
            raise ValueError(f"{source}: missing {key} column; cannot safely separate night/day")
    output, rejected = [], []
    for line_number, raw_row in enumerate(reader, start+2):
        if not raw_row or max(indices.values()) >= len(raw_row):
            continue
        r = {k: raw_row[i].strip() for k, i in indices.items()}
        if r["symbol"] != "TX" or r["session"] not in ("盤後", "盤後交易時段", "夜盤"):
            continue
        if not re.fullmatch(r"\d{6}", r["contract"]):
            continue  # Reject spreads/weekly contracts, never splice contracts.
        try:
            output.append(normalized(r["date"], r["contract"], r["open"], r["high"],
                                     r["low"], r["close"], r["volume"], source))
        except ValueError as exc:
            rejected.append({"source": source, "line": line_number, "reason": str(exc)})
    return output, rejected


def front_contracts(rows):
    by_key = {}
    for row in rows:
        validate(row)
        key = row["trading_date"], row["contract"]
        if key in by_key:
            a, b = by_key[key], row
            if any(number(a[k]) != number(b[k]) for k in ("open", "high", "low", "close", "volume")):
                raise ValueError(f"Conflicting snapshots for {key}; use a consistent snapshot")
        else:
            by_key[key] = row
    chosen = {}
    for (d, contract), row in sorted(by_key.items()):
        chosen.setdefault(d, row)  # Smallest eligible monthly contract, no future liquidity.
    return chosen


def save(folder, rows, manifest, rejected):
    chosen = front_contracts(rows)
    if not chosen:
        raise ValueError("No valid TX night rows found; no empty training feature file is produced")
    with (folder/"night_sessions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(chosen[d] for d in sorted(chosen))
    write_json(folder/"audit.json", {
        "source": DOWNLOAD_URL, "source_files_sha256": manifest,
        "session": "TX monthly nearest valid, night only", "days": len(chosen),
        "first_date": min(chosen), "last_date": max(chosen), "rejected_rows": rejected,
        "features": FEATURES, "availability": "07:00 on attributed date is an assumption; validate live release before production",
        "session_granularity": "session OHLC summary, not intranight minute path",
        "retrieved_at": datetime.now(timezone.utc).isoformat()})
    print(folder/"night_sessions.csv", flush=True)


def import_files(args):
    files = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in (".csv", ".zip"))
    if not files:
        raise ValueError("No CSV/ZIP files in --input-dir")
    rows, rejected, manifest = [], [], {}
    for path in files:
        manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                # Stream archive contents into memory one member at a time; never extract paths.
                for name in z.namelist():
                    if name.lower().endswith(".csv"):
                        data, bad = csv_rows(z.read(name), str(path)+"!"+name)
                        rows.extend(data); rejected.extend(bad)
        else:
            data, bad = csv_rows(path.read_bytes(), str(path))
            rows.extend(data); rejected.extend(bad)
    save(args.output_dir, rows, manifest, rejected)


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.current, self.cell = [], None, None
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr": self.current = []
        if tag in ("td", "th") and self.current is not None: self.cell = []

    def handle_data(self, data):
        self.text.append(data)
        if self.cell is not None: self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            if self.current is not None: self.current.append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr" and self.current is not None:
            self.rows.append(self.current); self.current = None


def parse_report(text, target, source):
    parser = ReportParser(); parser.feed(text)
    content = re.sub(r"\s+", "", "".join(parser.text))
    displayed = re.search(r"日期[：:]([0-9]{4}/[0-9]{1,2}/[0-9]{1,2})", content)
    if not displayed or iso_date(displayed.group(1)) != target:
        raise ValueError("Server did not return requested date; refusing today's fallback report")
    if "盤後交易時段行情表" not in content:
        raise ValueError("Response is not a night session report")
    output = []
    for row in parser.rows:
        if len(row) < 9 or row[0].strip() != "TX" or not re.fullmatch(r"\d{6}", row[1].strip()):
            continue
        try:
            output.append(normalized(target, row[1], *row[2:6], row[8], source))
        except ValueError:
            continue
    if not output:
        raise ValueError("Night report has no valid monthly TX contracts")
    return output


def fetch(args):
    with args.calendar.open(encoding="utf-8-sig", newline="") as f:
        dates = sorted({r["date"] for r in csv.DictReader(f) if args.start <= r["date"] <= args.end
                        and number(r.get("etl:adj_open")) is not None
                        and float(r["etl:adj_open"]) > 0})
    if args.target_date:
        target = iso_date(args.target_date)
        if not args.start <= target <= args.end:
            raise ValueError("--target-date must lie inside --start/--end")
        dates = sorted(set(dates) | {target})
    if not dates:
        raise ValueError("Calendar has no usable stock dates in requested range")
    raw_dir = args.output_dir/"raw"; raw_dir.mkdir()
    rows, manifest, rejected = [], {}, []
    if args.history_file:
        with args.history_file.open(encoding="utf-8-sig", newline="") as f:
            rows = [validate(r) for r in csv.DictReader(f)]
        manifest[str(args.history_file)] = hashlib.sha256(args.history_file.read_bytes()).hexdigest()
    for i, d in enumerate(dates):
        url = REPORT_URL+"?"+urllib.parse.urlencode({"queryType": "2", "marketCode": "1",
                "commodity_id": "TX", "queryDate": d.replace("-", "/")})
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ML-course-night-session-research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r: raw = r.read()
            path = raw_dir/(d+".html")
            with path.open("xb") as f: f.write(raw)
            manifest[str(path)] = hashlib.sha256(raw).hexdigest()
            rows.extend(parse_report(decode(raw), d, str(path)))
        except Exception as exc:
            write_json(args.output_dir/"fetch_failure.json", {
                "date": d, "url": url, "error": str(exc), "completed_dates": i,
                "status": "FAILED; no candidate model or backtest claimed",
                "manual_fallback": DOWNLOAD_URL,
                "action": "Import official annual ZIP/monthly CSV in a NEW output directory"})
            raise RuntimeError(f"{d}: download/validation failed. See fetch_failure.json; use official CSV/ZIP import.") from exc
        print(f"Night session {i+1}/{len(dates)}: {d}", flush=True)
        if i+1 < len(dates): time.sleep(1.0)
    save(args.output_dir, rows, manifest, rejected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import"); imp.add_argument("--input-dir", type=Path, required=True)
    get = sub.add_parser("fetch"); get.add_argument("--calendar", type=Path, default=Path("data/merged/2330.csv"))
    get.add_argument("--start", default="2020-01-01"); get.add_argument("--end", required=True)
    get.add_argument("--target-date", help="Explicit new target, even when absent from stock calendar")
    get.add_argument("--history-file", type=Path, help="Preserve/import existing normalized history for an incremental fetch")
    for q in (imp, get): q.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists(): p.error("Choose a NEW output directory; existing files are preserved")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    import_files(args) if args.command == "import" else fetch(args)


if __name__ == "__main__": main()
