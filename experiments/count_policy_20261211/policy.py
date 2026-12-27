"""Point-in-time restrictions for ordinary TWSE/TPEx stocks in the course universe."""
import csv
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import math

TAIPEI = timezone(timedelta(hours=8))
BLANKET_ANNOUNCED = '2026-11-21'
# Limit our reviewed blanket interval; later dates require a dated declaration.
REVIEWED_THROUGH = '2026-12-11'
CONDITIONAL = [('2020-03-20','2020-06-09'),('2022-10-24','2023-02-23'),
               ('2026-11-20','2026-11-20')]


def read_overrides(path, as_at=None):
    rows = {}
    if path:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                day, stock = row['date'], row['code']
                cutoff = datetime.combine(datetime.fromisoformat(day).date(),time(8,30),TAIPEI)
                announced = datetime.fromisoformat(row['announced_at'])
                if (announced.tzinfo is None or announced > cutoff or not row['source']
                        or (as_at is not None and announced > as_at)
                        or row['restricted'] not in ('0','1') or (day,stock) in rows):
                    raise ValueError(f'Invalid point-in-time policy row: {day}, {stock}')
                rows[day,stock] = int(row['restricted'])
    return rows


def features(day, stock, drop, overrides):
    for key in [(day,stock),(day,'*')]:
        if key in overrides:
            flag = overrides[key]
            return flag, (drop if flag else 0.), 'announcement'
    if '2026-11-23' <= day <= REVIEWED_THROUGH:
        return 1.,drop,'blanket'
    if any(start <= day <= end for start,end in CONDITIONAL) and math.isfinite(drop):
        # Adjusted close is a proxy for the exchange reference. Only infer a
        # positive trigger; absence of this trigger cannot prove exemption.
        if drop >= .035+1e-10:
            return 1.,drop,'threshold_proxy'
    return math.nan, math.nan, 'unknown'
