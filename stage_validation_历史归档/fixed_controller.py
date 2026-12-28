"""Fixed-order high-level driver; communicates only through a small IPC protocol."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("grasp", "lift", "handover", "place")


def validate_reply(reply, expected_stage, budget):
    expected = {"type": "budget_elapsed", "stage": expected_stage, "budget_steps": budget}
    if reply != expected:
        raise ValueError("Worker returned a non-whitelisted response")
    return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--output", type=Path, default=HERE / "fixed_runs")
    args = parser.parse_args()
    config = json.loads((HERE / "budgets.json").read_text())
    budgets = config["budgets_physics_steps"]
    if list(budgets) != list(ORDER) or any(type(budgets[s]) is not int or budgets[s] <= 0 for s in ORDER):
        raise ValueError("Invalid fixed budget configuration")
    # Spawn avoids sharing the simulator object or its memory with this process.
    from simulation_worker import worker_main
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker_main, args=(child, args.seed, str(args.output.resolve()), budgets))
    process.start()
    child.close()
    try:
        for stage in ORDER:
            parent.send({"type": "run_stage", "stage": stage})
            if not parent.poll(240):
                raise TimeoutError("Simulator did not finish the requested budget")
            reply = validate_reply(parent.recv(), stage, budgets[stage])
            print(json.dumps(reply, ensure_ascii=False), flush=True)
        parent.send({"type": "finish"})
    finally:
        parent.close()
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"Simulator worker failed (exit code {process.exitcode})")


if __name__ == "__main__":
    main()
