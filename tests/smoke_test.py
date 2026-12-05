"""End-to-end smoke test on small FAKE data with the real UNSW-NB15 column layout.
Checks that every script runs; says nothing about real performance.
Run before pushing: python tests/smoke_test.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ("dur spkts dpkts sbytes dbytes rate sttl dttl sload dload sloss dloss sinpkt dinpkt "
           "sjit djit swin stcpb dtcpb dwin tcprtt synack ackdat smean dmean trans_depth "
           "response_body_len ct_srv_src ct_state_ttl ct_dst_ltm ct_src_dport_ltm "
           "ct_dst_sport_ltm ct_dst_src_ltm is_ftp_login ct_ftp_cmd ct_flw_http_mthd "
           "ct_src_ltm ct_srv_dst is_sm_ips_ports").split()
CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
           "Analysis", "Backdoor", "Shellcode", "Worms"]
PROBS = [0.40, 0.20, 0.15, 0.09, 0.06, 0.05, 0.02, 0.012, 0.012, 0.006]


def fake(n, seed):
    rng = np.random.default_rng(seed)
    cat = rng.choice(CLASSES, size=n, p=PROBS)
    df = pd.DataFrame({"id": np.arange(1, n + 1)})
    shift = pd.Series(cat).map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for col in NUMERIC:
        df[col] = rng.lognormal(mean=1 + 0.15 * shift, sigma=1.0, size=n).round(3)
    df.insert(2, "proto", rng.choice(["tcp", "udp", "arp", "ospf", "sctp"], n))
    df.insert(3, "service", rng.choice(["-", "http", "dns", "ftp", "smtp"], n))
    df.insert(4, "state", rng.choice(["FIN", "INT", "CON", "REQ"], n))
    df["attack_cat"] = cat
    df["label"] = (cat != "Normal").astype(int)
    return df


with tempfile.TemporaryDirectory() as tmp:
    data, res = Path(tmp, "data"), Path(tmp, "results")
    data.mkdir()
    fake(6000, 0).to_csv(data / "UNSW_NB15_training-set.csv", index=False)
    fake(3000, 1).to_csv(data / "UNSW_NB15_testing-set.csv", index=False)
    env = {**os.environ, "IDS_DATA_DIR": str(data), "IDS_RESULTS_DIR": str(res)}
    steps = [["00_check_data.py"], ["01_eda.py"]]
    for task in ("binary", "multi"):
        steps += [["02_baselines.py", "--task", task, "--quick"],
                  ["03_linear_svm.py", "--task", task, "--quick"],
                  ["04_kernel_svm.py", "--task", task, "--quick", "--n", "1000"],
                  ["05_final_test_eval.py", "--task", task, "--quick"]]
    steps += [["06_error_analysis.py"], ["06_error_analysis.py", "--validation", "--quick"]]
    for s in steps:
        print(">>", " ".join(s), flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / s[0]), *s[1:]], env=env,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-4000:])
            sys.exit(f"FAILED: {s[0]}")

    tables = res / "tables"
    binary_preds = pd.read_csv(res / "predictions" / "test_predictions_binary.csv")
    normals = binary_preds.loc[binary_preds["label"].eq(0)]
    for feature in ("service", "proto"):
        alarms = pd.read_csv(tables / f"binary_false_alarms_by_{feature}.csv")
        counts = alarms.loc[alarms["model"].eq("linear_svm")].set_index(feature)
        expected = normals.groupby(feature)["pred_linear_svm"].agg(["size", "sum"])
        pd.testing.assert_series_equal(counts["n_normal"].sort_index(), expected["size"],
                                       check_names=False)
        pd.testing.assert_series_equal(counts["false_alarms"].sort_index(), expected["sum"],
                                       check_names=False)

    multi_preds = pd.read_csv(res / "predictions" / "test_predictions_multi.csv")
    confusions = pd.read_csv(tables / "multi_confusions.csv")
    linear_errors = confusions.loc[confusions["model"].eq("linear_svm"), "n_errors"].sum()
    assert linear_errors == multi_preds["attack_cat"].ne(multi_preds["pred_linear_svm"]).sum()
    thresholds = pd.read_csv(tables / "binary_threshold_validation_quick.csv").set_index("policy")
    assert thresholds.loc["target_far", "false_alarm_rate"] <= 0.01
    weights = pd.read_csv(tables / "multi_class_weight_recall_validation_quick.csv")
    np.testing.assert_allclose(weights["delta_recall_pp"],
                               100 * (weights["recall_balanced"] - weights["recall_None"]),
                               atol=1e-10)
    print("\nall scripts ran OK; outputs:", sorted(p.name for p in res.rglob("*.*")))
