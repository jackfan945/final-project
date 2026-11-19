"""Focused checks for outcome isolation and preservation of previous files."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode=True
import daily_v2 as v2


class DailyTests(unittest.TestCase):
    def fixture(self, folder):
        fields=["date",*v2.old.PRICE,v2.old.VOLUME,"y"]
        rows=[]
        for dt,closing in [("2026-11-09",101),("2026-11-10",102),("2026-11-11",103)]:
            rows.append(dict(zip(fields,[dt,100,110,90,closing,1000,1])))
        with (folder/"2330.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        with (folder/"global_data.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["date",*v2.old.GLOBAL])
            w.writerows([[dt,20,100,100,100,100,-1000] for dt in ("2026-11-09","2026-11-10","2026-11-11")])

    def test_forecast_features_ignore_future_outcomes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);self.fixture(folder)
            a,_,_=v2.build(folder,{"2330"},["2026-11-11"],"2026-11-10")
            path=folder/"2330.csv"
            original=path.read_text()
            text=original.replace("2026-11-11,100,110,90,103,1000,1","2026-11-11,100,500,1,400,1000,1")
            self.assertNotEqual(original,text)
            path.write_text(text)
            b,_,_=v2.build(folder,{"2330"},["2026-11-11"],"2026-11-10")
            self.assertEqual(a,b)
            self.assertIsNone(next(r[3] for r in b if r[1]=="2026-11-11"))

    def test_predictions_do_not_use_evaluation_labels(self):
        d=len(v2.old.FEATURES)
        reg={"median":[0.]*d,"mean":[0.]*d,"std":[1.]*d,"coefficients":[.001]+[.01]*d}
        model={"config":v2.CANDIDATES[-1],"relative":reg,"market":reg}
        rows=[(str(i),"2026-11-12",[i/100]*d,.1) for i in range(50)]
        a=v2.decisions(rows,model,{str(i) for i in range(50)})
        b=v2.decisions([(s,dt,x,-.1) for s,dt,x,y in rows],model,{str(i) for i in range(50)})
        self.assertEqual([(r["stock_id"],r["prediction"]) for r in a],[(r["stock_id"],r["prediction"]) for r in b])
        missing=v2.decisions([(s,dt,x,None) for s,dt,x,y in rows],model,{str(i) for i in range(50)})
        self.assertEqual([(r["stock_id"],r["prediction"]) for r in a],[(r["stock_id"],r["prediction"]) for r in missing])

    def test_existing_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"keep.txt";p.write_text("keep")
            result=subprocess.run([sys.executable,str(Path(v2.__file__)),"tune","--template","absent.csv","--output-dir",temp],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("NEW output directory",result.stderr)
            self.assertEqual(p.read_text(),"keep")

    def test_placeholder_global_price_is_missing(self):
        cleaned=v2.clean_row({col:-1 for col in v2.old.GLOBAL},True)
        self.assertTrue(all(v=="" for v in cleaned.values()))
        self.assertEqual(v2.clean_row({"TX_OI":-1000},True)["TX_OI"],"-1000.0")


if __name__=="__main__":
    unittest.main()
