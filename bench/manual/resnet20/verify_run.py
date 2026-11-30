"""Recompute key budgets and logit errors from one clean manual ResNet-20 run."""
import argparse
from collections import Counter
from math import isclose, isfinite, log2, prod, sqrt
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path):
    lines = path.read_text().splitlines()

    def rows(tag):
        return [dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
                for line in lines if line.startswith(tag + " ")]

    def one(tag):
        row, = rows(tag)
        return row

    def sequence(tag):
        line, = (line for line in lines if line.startswith(tag + " "))
        return list(map(int, line.split()[1:]))

    q, p = sequence("Q_PRIMES"), sequence("P_PRIMES")
    fixture_path = Path(__file__).resolve().parent / "fixtures/relu_precision_fixture_q43.txt"
    fixture = fixture_path.read_text().split()
    require((len(q), len(p)) == (43, 22) and q + p == list(map(int, fixture[3:68])),
            "unexpected Q/P prime table")

    network = one("NETWORK_METADATA")
    require([network[k] for k in ("status", "topology_blocks", "bootstrap_points", "input_q",
                                  "stem_output_q", "relu_output_q")] == ["PASS", "9", "18", "25", "24", "8"],
            "incomplete network or unexpected levels")
    boot = one("CONTINUOUS_PREPARE_BOOTSTRAP")
    require(boot["implementation"] == "s2c-first-degree22-da3-q43-dnum4-real-only" and
            [boot[k] for k in ("degree", "double_angle", "evalmod_q_out")] == ["22", "3", "24"],
            "unexpected bootstrap circuit")
    audits = rows("RETEST_SECRET_AUDIT") + rows("SECRET_AUDIT")
    weight_and_limbs = {"main": (32768, 54), "main_evaluation_copy": (32768, 65), "ephemeral": (32, 65)}
    for audit in audits:
        weight = int(audit.get("actual_HW", audit.get("actual_h")))
        limbs = int(audit.get("limbs", audit.get("rns_limbs")))
        require(weight_and_limbs.pop(audit["role"]) == (weight, limbs) and
                all(audit[field] == "PASS" for field in ("nonzero", "ternary", "RNS")),
                "secret audit failed")
    require(not weight_and_limbs, "missing secret audit")

    keys = [key for key in rows("KEY_BUDGET") if "kind" in key]
    expected = {"input_public": 1, "relin": 10, "rotation": 8, "application_relin": 13,
                "application_rotation": 6, "main_to_ephemeral": 1, "ephemeral_to_main": 1}
    require(Counter(key["kind"] for key in keys) == expected, "unexpected public key inventory")
    peak = 0
    for key in keys:
        nq, np = int(key["storage_q"]), int(key["P"])
        active = int(key.get("active_q", nq))
        digits = 1 if active <= 28 else 2 if active <= 37 else 3 if active <= 42 else 4
        moduli = q[:nq] + (p + q[nq:])[:np]
        require(0 < active <= nq <= len(q) and len(set(moduli)) == nq + np and
                np == (active + digits - 1) // digits, "unexpected key base")
        bits = log2(prod(moduli))
        require(bits < 1782 and isclose(bits, float(key["log2_pq"]), abs_tol=1e-5),
                "stored public key exceeds budget or disagrees with log")
        peak = max(peak, bits)
    budget = one("NETWORK_KEY_BUDGET")
    require(budget["status"] == "PASS" and budget["global_relin"] == budget["global_rotation"] == "absent"
            and isclose(peak, float(budget["max_log2_pq"]), abs_tol=1e-5), "key budget did not pass")
    resident = one("APPLICATION_KEYS_READY")
    graph = one("CUDA_GRAPH_PREPARED")
    require(resident["resident"] == "true" and resident["swaps"] == "false" and
            graph["devices"] == "1" and graph["setup_in_online"] == "false", "unexpected residency")
    samples = rows("CONTINUOUS_TIMING_RESULT")
    metadata = rows("RETEST_RESULT_METADATA")

    def vectors(tag):
        return [list(map(float, line.split()[2:])) for line in lines if line.startswith(tag + " ")]

    outputs, references = vectors("RETEST_LOGITS"), vectors("RETEST_REFERENCE_LOGITS")
    require(len(samples) > 0 and len(samples) == len(metadata) == len(outputs) == len(references),
            "incomplete inference or missing logit records")
    wall, events = [], []
    for index, (sample, meta, output, reference) in enumerate(zip(samples, metadata, outputs, references), 1):
        require(int(sample["iteration"]) == int(meta["iteration"]) == index and
                int(sample["iterations"]) == len(samples) and
                [sample[k] for k in ("mode", "cuda_graph", "devices", "transfer_bytes", "accuracy")] ==
                ["clean_wall_no_cupti", "true", "1", "0", "PASS"], "unexpected timing sample")
        require(len(output) == len(reference) == 10 and all(map(isfinite, output + reference)) and
                output == outputs[0] and reference == references[0], "invalid replay logits")
        errors = [x - y for x, y in zip(output, reference)]
        worst = max(map(abs, errors))
        rms = sqrt(sum(e * e for e in errors) / len(errors))
        pred = max(range(10), key=output.__getitem__)
        require(worst <= 0.1 and isclose(worst, float(sample["max_logit_error"]), abs_tol=1e-9) and
                pred == max(range(10), key=reference.__getitem__) == int(sample["prediction"]) and
                int(meta["q"]) == 3 and isclose(float(meta["log_scale"]), 40, abs_tol=1e-6),
                "output failed the reference comparison")
        wall.append(float(sample["wall_ms"]))
        events.append(float(sample["cuda_event_ms"]))
        require(all(isfinite(x) and x > 0 for x in (wall[-1], events[-1])), "invalid latency")
    print(f"{path.name}  samples={len(wall)}  wall_median_ms={median(wall):.3f}  "
          f"wall_range_ms={min(wall):.3f}..{max(wall):.3f}  event_median_ms={median(events):.3f}\n"
          f"  prediction={pred}  label={metadata[0]['true_label']}  max_abs={worst:.9f}  "
          f"rms={rms:.9f}  peak_log2_qp={peak:.6f}  graph_nodes={graph['nodes']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    for log in parser.parse_args().logs:
        verify(log)
