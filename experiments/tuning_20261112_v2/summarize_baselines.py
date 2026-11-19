"""Derive all-up/down and perfect-information bounds on the common eval panel."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir",type=Path,required=True)
    a=p.parse_args()
    groups=defaultdict(list)
    with (a.results_dir/"validation_predictions.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["candidate"]=="legacy_ridge15":
                groups[row["fold"]].append(float(row["r"]))
    output=[]
    for fold,returns in groups.items():
        mean=sum(returns)/len(returns)
        output.append({"fold":fold,"cells":len(returns),"all_up":mean,"all_down":-mean,
                       "perfect_information_bound":sum(map(abs,returns))/len(returns)})
    with (a.results_dir/"market_baselines.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
    for row in output:
        print(row)


if __name__=="__main__":
    main()
