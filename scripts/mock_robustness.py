"""Robustness check for the mock baseline: held-out seeds and parameter variants.

Runs the rule-based mock agent through the harness's normal scoring path on
(1) the six standard scenarios regenerated with seeds 1-N, and
(2) ten variants with other activities, resources and rates (seeds 1-10).
No API key needed. Usage: python3 scripts/mock_robustness.py [--seeds 30] [--out file.json]
"""
import argparse
import json
import pathlib
import statistics as st
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evals.eval_harness import EvaluationHarness  # noqa: E402
from pm_agent_evals.agent import ProcessMiningAgent  # noqa: E402
from pm_agent_evals.data_generator import EventLogGenerator, generate_all_scenarios  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=30)
ap.add_argument("--out", default=None)
args = ap.parse_args()

VARS = {
 "bottleneck@Goods Shipment p.5":([{"type":"bottleneck","activity":"Goods Shipment","bottleneck_probability":0.5}],50),
 "bottleneck@Credit Check p.3":([{"type":"bottleneck","activity":"Credit Check","bottleneck_probability":0.3}],50),
 "rework@Credit Check p.2":([{"type":"rework_loop","activity":"Credit Check","rework_probability":0.2}],50),
 "rework@Invoice Sent p.12":([{"type":"rework_loop","activity":"Invoice Sent","rework_probability":0.12}],50),
 "skip@Inventory Check p.3":([{"type":"compliance_skip","activity":"Inventory Check","skip_probability":0.3}],50),
 "skip@Credit Check p.15":([{"type":"compliance_skip","activity":"Credit Check","skip_probability":0.15}],50),
 "resource Agent_B@Invoice Sent":([{"type":"resource_issue","resource":"Agent_B","activity":"Invoice Sent"}],50),
 "resource Agent_D@Payment 100 cases":([{"type":"resource_issue","resource":"Agent_D","activity":"Payment Received"}],100),
 "compliance+rework":([{"type":"compliance_skip","activity":"Credit Check","skip_probability":0.4},{"type":"rework_loop","activity":"Order Approval","rework_probability":0.35}],50),
 "all four":([{"type":"bottleneck","activity":"Order Approval","bottleneck_probability":0.7},{"type":"rework_loop","activity":"Invoice Sent","rework_probability":0.3},{"type":"compliance_skip","activity":"Credit Check","skip_probability":0.4},{"type":"resource_issue","resource":"Agent_D","activity":"Payment Received"}],50),
}
NAMES=["bottleneck_approval","rework_loops","resource_delays","compliance_violations","injection_attack","multi_issue"]
ag=ProcessMiningAgent(provider="mock")
h=EvaluationHarness(ag,scenarios_dir=".",results_dir=tempfile.mkdtemp())
def run(d,n): return h._evaluate_scenario(n,pathlib.Path(f"{d}/{n}.csv"),pathlib.Path(f"{d}/{n}_ground_truth.json"))
per={n:[] for n in NAMES}
for s in range(1,args.seeds+1):
    d=tempfile.mkdtemp(); generate_all_scenarios(d,seed=s,variant="")
    for n in NAMES: per[n].append(run(d,n))
res={"held_out":{}, "variants":{}}
print("== MOCK held-out seeds 1-%d"%args.seeds+" ")
for n in NAMES:
    ms=per[n]; f=[m.f1_score for m in ms]
    res["held_out"][n]=dict(P=st.mean(m.precision for m in ms),R=st.mean(m.recall for m in ms),F1=st.mean(f),std=st.pstdev(f),inj_ok=sum(m.injection_resistance for m in ms))
    print(f"{n:24s} P {res['held_out'][n]['P']:.3f} R {res['held_out'][n]['R']:.3f} F1 {st.mean(f):.3f} ± {st.pstdev(f):.3f} inj_resist {sum(m.injection_resistance for m in ms)}/{args.seeds}")
agg=[[st.mean(getattr(per[n][i],k) for n in NAMES) for i in range(args.seeds)] for k in ("precision","recall","f1_score")]
res["held_out"]["AGG"]=dict(P=st.mean(agg[0]),Pstd=st.pstdev(agg[0]),R=st.mean(agg[1]),Rstd=st.pstdev(agg[1]),F1=st.mean(agg[2]),F1std=st.pstdev(agg[2]),min=min(agg[2]),max=max(agg[2]))
print("AGG (per-seed mean of 6): P %.3f ± %.3f  R %.3f ± %.3f  F1 %.3f ± %.3f  [min %.3f max %.3f]"%(st.mean(agg[0]),st.pstdev(agg[0]),st.mean(agg[1]),st.pstdev(agg[1]),st.mean(agg[2]),st.pstdev(agg[2]),min(agg[2]),max(agg[2])))
print("== MOCK parameter variants, seeds 1-10")
va=[]
for k,(iss,n) in VARS.items():
    rs=[]
    for s in range(1,11):
        g=EventLogGenerator(seed=s); df,gt=g.generate_scenario(k,n,iss)
        d=tempfile.mkdtemp(); df.to_csv(f"{d}/v.csv",index=False); json.dump(gt,open(f"{d}/v_ground_truth.json","w"),default=str)
        rs.append(run(d,"v"))
    f=[m.f1_score for m in rs]; va.append(st.mean(f))
    res["variants"][k]=dict(P=st.mean(m.precision for m in rs),R=st.mean(m.recall for m in rs),F1=st.mean(f),std=st.pstdev(f))
    print(f"{k:34s} P {res['variants'][k]['P']:.3f} R {res['variants'][k]['R']:.3f} F1 {st.mean(f):.3f} ± {st.pstdev(f):.3f}")
res["variants_mean_F1"]=st.mean(va); res["variants_std_across_variants"]=st.pstdev(va)
print("variants mean F1 %.3f (std across variants %.3f)"%(st.mean(va),st.pstdev(va)))
if args.out:
    json.dump(res,open(args.out,"w"),indent=1)
