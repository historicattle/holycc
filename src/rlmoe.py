"""Local PolyBench LLVM recipe selection with a one-decision DQN."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import copy
import csv
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "test/medium/polybench/polybench-c-4.2.1-beta"
RESULTS = ROOT / "results"
DATASETS = ("MINI", "SMALL", "MEDIUM", "LARGE", "EXTRALARGE")
VARIANTS = ("O0", "O1", "O2", "O3", "holycc")
FLAGS = ("--no-default-config", "-march=raptorlake", "-mtune=raptorlake",
         "-fno-fast-math", "-ffp-contract=on", "-fno-lto")
SEED, CORE, UPDATES, BATCH_SIZE = 7, 4, 20_000, 128


@dataclass(frozen=True)
class Recipe:
    name: str
    pipeline: str
    flags: tuple[str, ...] = ()


_UNROLL = "function(loop-simplify,lcssa,loop-unroll,instcombine,simplifycfg)"
_VECTOR = "function(loop-simplify,lcssa,loop-vectorize,instcombine,simplifycfg)"
RECIPES = (
    Recipe("llvm-o3-pipeline", "default<O3>"),
    Recipe("loop-interchange",
           "function(loop-simplify,lcssa,loop(loop-interchange),instcombine,simplifycfg)",
           ("-enable-loopinterchange",)),
    Recipe("unroll-max4", _UNROLL,
           ("-unroll-max-count=4", "-unroll-full-max-count=4",
            "-unroll-allow-partial", "-unroll-runtime")),
    Recipe("unroll-max8", _UNROLL,
           ("-unroll-max-count=8", "-unroll-full-max-count=8",
            "-unroll-allow-partial", "-unroll-runtime")),
    Recipe("vector-width4-interleave1", _VECTOR,
           ("-force-vector-width=4", "-force-vector-interleave=1")),
    Recipe("vector-width4-interleave2", _VECTOR,
           ("-force-vector-width=4", "-force-vector-interleave=2")),
    Recipe("vector-width8-interleave1", _VECTOR,
           ("-force-vector-width=8", "-force-vector-interleave=1")),
    Recipe("vector-width8-interleave2", _VECTOR,
           ("-force-vector-width=8", "-force-vector-interleave=2")),
    Recipe("slp-vectorize", "function(slp-vectorizer,vector-combine,instcombine,simplifycfg)"),
    Recipe("unroll-and-jam-2",
           "function(loop-simplify,lcssa,loop(loop-unroll-and-jam),instcombine,simplifycfg)",
           ("-enable-unroll-and-jam", "-unroll-and-jam-count=2")),
    Recipe("distribute-vectorize",
           "function(loop-simplify,lcssa,loop-distribute,loop-vectorize,instcombine,simplifycfg)",
           ("-enable-loop-distribute",)),
    Recipe("licm", "function(loop-simplify,lcssa,loop-mssa(licm),instcombine,simplifycfg)"),
    Recipe("gvn-hoist-sink", "function(gvn-hoist,gvn-sink,gvn,instcombine,simplifycfg)"),
    Recipe("newgvn-cleanup", "function(newgvn,instcombine,adce,simplifycfg)"),
    Recipe("scalar-cleanup", "function(sroa,instcombine,sccp,adce,simplifycfg)"),
    Recipe("aggressive-combine",
           "function(aggressive-instcombine,instcombine,jump-threading,simplifycfg)"),
)
OPCODES = tuple("""add addrspacecast alloca and ashr atomicrmw bitcast br call callbr
catchpad catchret catchswitch cmpxchg extractelement extractvalue fadd fcmp fdiv
fence fmul fneg fpext fptosi fptoui fptrunc frem fsub getelementptr icmp indirectbr
insertelement insertvalue inttoptr invoke landingpad load lshr mul or phi ptrtoint
resume ret sdiv select sext shl shufflevector srem store sub switch trunc udiv
unreachable urem va_arg xor zext freeze sitofp uitofp other""".split())
OPCODE_INDEX = {name: i for i, name in enumerate(OPCODES)}
STRUCTURAL = """instructions functions declarations blocks edges backedges
conditional_branches returns calls intrinsics phis allocas loads stores geps
floating integer comparisons casts vector_instructions vector_lanes loop_metadata
memory_bytes constants constant_sum constant_max block_max globals external_calls
selects divisions switches""".split()
FEATURE_DIM = 2 * len(OPCODES) + len(STRUCTURAL) + 128
_LABEL = re.compile(r'^([\w.$-]+|"[^"]+"):\s*(?:;.*)?$')
_VECTOR_TYPE = re.compile(r"<\s*(\d+)\s+x\s+")
_INTEGER = re.compile(r"(?<![\w.%!])[-+]?\d+(?![\w.])")


def extract_ir_features(text: str) -> np.ndarray:
    """Opcode/vector histograms, CFG statistics and local opcode bigrams."""
    hist = np.zeros((2, len(OPCODES)))
    bigrams = np.zeros(128)
    s = dict.fromkeys(STRUCTURAL, 0.0)
    inside, previous, block_size = False, None, 0
    order, edges, current = {}, [], "entry"
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("declare "):
            s["declarations"] += 1
            continue
        if line.startswith("define "):
            inside, previous, block_size = True, None, 0
            s["functions"] += 1
            order, edges, current = {}, [], "entry"
            continue
        if not inside:
            s["globals"] += line.startswith("@")
            continue
        if line == "}":
            s["block_max"] = max(s["block_max"], block_size)
            s["backedges"] += sum(t in order and order[t] <= order.get(b, 0)
                                  for b, t in edges)
            inside = False
            continue
        label = _LABEL.match(line)
        if label:
            s["block_max"] = max(s["block_max"], block_size)
            current = label[1].strip('"')
            order[current] = len(order)
            s["blocks"] += 1
            previous, block_size = None, 0
            continue
        if not line or line.startswith((";", "!", "]")):
            continue
        instruction = line.split(" = ", 1)[-1]
        words = instruction.split()
        opcode = words[1] if words[0] in ("tail", "musttail", "notail") else words[0]
        if opcode not in OPCODE_INDEX:
            continue
        if not order:
            order[current] = 0
            s["blocks"] += 1
        index = OPCODE_INDEX[opcode]
        hist[0, index] += 1
        lanes = [int(n) for n in _VECTOR_TYPE.findall(instruction)]
        if lanes:
            hist[1, index] += 1
            s["vector_instructions"] += 1
            s["vector_lanes"] += max(lanes)
        if previous is not None:
            bigrams[zlib.crc32(f"{previous}/{opcode}".encode()) % 128] += 1
        previous = opcode
        block_size += 1
        s["instructions"] += 1
        for key, condition in {
            "conditional_branches": opcode == "br" and instruction.startswith("br i1 "),
            "returns": opcode == "ret", "phis": opcode == "phi",
            "allocas": opcode == "alloca", "loads": opcode == "load",
            "stores": opcode == "store", "geps": opcode == "getelementptr",
            "floating": opcode.startswith("f") and opcode != "freeze",
            "integer": opcode in ("add", "sub", "mul", "sdiv", "udiv", "and", "or",
                                  "xor", "shl", "lshr", "ashr"),
            "comparisons": opcode in ("icmp", "fcmp"),
            "casts": opcode in ("bitcast", "sext", "zext", "trunc", "fpext", "fptrunc",
                                "sitofp", "fptosi", "ptrtoint", "inttoptr"),
            "selects": opcode == "select",
            "divisions": opcode in ("sdiv", "udiv", "fdiv", "srem", "urem", "frem"),
            "switches": opcode == "switch", "loop_metadata": "!llvm.loop" in instruction,
        }.items():
            s[key] += condition
        if opcode in ("call", "invoke", "callbr"):
            s["calls"] += 1
            s["intrinsics"] += "@llvm." in instruction
            s["external_calls"] += "@llvm." not in instruction
        if opcode in ("br", "switch", "indirectbr", "invoke", "callbr"):
            targets = re.findall(r'label\s+%([\w.$-]+|"[^"]+")', instruction)
            s["edges"] += len(targets)
            edges.extend((current, target.strip('"')) for target in targets)
        if opcode in ("load", "store", "alloca"):
            bits = re.search(r"\b(?:i(\d+)|(double)|(float))\b", instruction)
            if bits:
                s["memory_bytes"] += int(bits[1]) / 8 if bits[1] else (8 if bits[2] else 4)
        constants = [min(abs(int(n)), 1_000_000_000) for n in _INTEGER.findall(instruction)]
        s["constants"] += len(constants)
        s["constant_sum"] += sum(constants)
        s["constant_max"] = max(s["constant_max"], max(constants, default=0))
    return np.log1p(np.concatenate((hist.ravel(), list(s.values()), bigrams))).astype(np.float32)


def corpus() -> list[Path]:
    return sorted(p for p in CORPUS.rglob("*.c") if p.stem == p.parent.name)


def run(*args) -> str:
    return subprocess.run(list(map(str, args)), check=True, text=True,
                          stdout=subprocess.PIPE).stdout


def patch_harness(source: str) -> str:
    # Only the generated timer changes; no benchmark arithmetic is modified.
    return re.sub(r"static\s*\ndouble rtclock\(\)\s*\n\{.*?^\}", """static double rtclock(void)
{
  struct timespec tp;
  clock_gettime(CLOCK_MONOTONIC_RAW, &tp);
  return tp.tv_sec + tp.tv_nsec * 1.0e-9;
}""", source, flags=re.MULTILINE | re.DOTALL).replace(
        'printf ("%0.6f\\n",', 'printf ("%0.9f\\n",')


class Compiler:
    """Disposable build workspace; nothing is looked up or reused across runs."""

    def __init__(self, work: Path):
        self.work = work
        self.utilities = CORPUS / "utilities"
        harness = work / "polybench.c"
        harness.write_text(patch_harness((self.utilities / "polybench.c").read_text()))
        self.harness = work / "polybench.o"
        run("/usr/bin/clang", *FLAGS, "-O2", "-DPOLYBENCH_TIME", "-I", self.utilities,
            "-c", harness, "-o", self.harness)

    def initial_ir(self, source: Path, dataset: str, directory: Path,
                   level: int = 2, dump: bool = False) -> Path:
        ir = directory / f"O{level}{'-dump' if dump else ''}.ll"
        run("/usr/bin/clang", *FLAGS, f"-O{level}", f"-D{dataset}_DATASET",
            "-DPOLYBENCH_TIME", *(["-DPOLYBENCH_DUMP_ARRAYS"] if dump else []),
            "-I", self.utilities, "-S", "-emit-llvm", source, "-o", ir)
        return ir

    def transform(self, ir: Path, action: int, directory: Path) -> Path:
        recipe = RECIPES[action - 1]
        output = directory / f"action-{action}{'-dump' if 'dump' in ir.stem else ''}.ll"
        run("/usr/bin/opt", "-S", "-mcpu=raptorlake", f"-passes={recipe.pipeline}",
            *recipe.flags, ir, "-o", output)
        return output

    def build(self, ir: Path, output: Path, level: int = 3) -> Path:
        obj = output.with_suffix(".o")
        run("/usr/bin/clang", *FLAGS, f"-O{level}", "-Xclang", "-disable-llvm-passes",
            "-c", ir, "-o", obj)
        run("/usr/bin/clang", *FLAGS, obj, self.harness, "-lm", "-o", output)
        return output


def sample(binary: Path) -> float:
    return float(run("/usr/bin/taskset", "-c", CORE, binary).strip())


def measure(binaries: dict, rounds: int, warmups: int, rng: random.Random) -> dict:
    """Fresh kernel timings; serial runs with randomized variant order."""
    samples = {key: [] for key in binaries}
    for i in range(-warmups, rounds):
        keys = list(binaries)
        rng.shuffle(keys)
        for key in keys:
            seconds = sample(binaries[key])
            if i >= 0:
                samples[key].append(seconds)
    return samples


def code_size(binary: Path) -> int:
    # LLVM's text column: code + read-only data, excluding writable data/BSS.
    return int(run("/usr/bin/llvm-size", binary).splitlines()[1].split()[0])


def reward(seconds: float, initial: float, action: int) -> float:
    return float(np.clip(10 * (math.log(initial / seconds) - 0.002), -10, 10)) if action else 0.0


def observation(features: np.ndarray, dataset: str, mean: np.ndarray,
                std: np.ndarray) -> np.ndarray:
    return np.concatenate((np.clip((features - mean) / std, -8, 8),
                           [float(dataset == d) for d in DATASETS])).astype(np.float32)


def torch_setup():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    return torch


def q_network():
    from torch import nn

    return nn.Sequential(nn.Linear(FEATURE_DIM + len(DATASETS), 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, len(RECIPES) + 1))


def dqn_step(network, target, optimizer, states, actions, rewards, next_states, dones):
    """Undiscounted DQN Bellman update; one-decision episodes have target = reward."""
    import torch
    from torch.nn import functional as F

    with torch.no_grad():
        expected = rewards + (~dones) * target(next_states).amax(dim=1)
    predicted = network(states).gather(1, actions[:, None]).squeeze(1)
    loss = F.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 10)
    optimizer.step()
    return loss.detach()


def fit_dqn(states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
            updates: int = UPDATES, device: str = "cuda"):
    torch = torch_setup()
    network = q_network().to(device)
    target = copy.deepcopy(network)
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4, fused=device == "cuda")
    # The replay stays on the GPU: no per-update CPU transfers or scalar syncs.
    s = torch.as_tensor(states, device=device)
    a = torch.as_tensor(actions, dtype=torch.long, device=device)
    r = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    done = torch.ones(BATCH_SIZE, dtype=torch.bool, device=device)
    for step in range(updates):
        idx = torch.randint(len(states), (BATCH_SIZE,), device=device)
        dqn_step(network, target, optimizer, s[idx], a[idx], r[idx], s[idx], done)
        if (step + 1) % 250 == 0:
            target.load_state_dict(network.state_dict())
    return network.eval().cpu()


def csv_writer(path: Path, columns: tuple):
    stream = path.open("w", newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    return stream, writer


def train(results: Path | None = None) -> None:
    results = RESULTS if results is None else results
    results.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    features, transitions = [], []
    stream, writer = csv_writer(results / "training.csv",
                               ("dataset", "kernel", "action", "round", "runtime_s", "reward"))
    with stream, tempfile.TemporaryDirectory(prefix="holycc-") as work:
        compiler = Compiler(Path(work))
        cases = [(source, dataset) for source in corpus() for dataset in DATASETS]
        for number, (source, dataset) in enumerate(cases, 1):
            with tempfile.TemporaryDirectory(dir=work) as case:
                directory = Path(case)
                ir = compiler.initial_ir(source, dataset, directory)
                features.append(extract_ir_features(ir.read_text()))
                binaries = {0: compiler.build(ir, directory / "stop")}

                def build_action(action):
                    transformed = compiler.transform(ir, action, directory)
                    return action, compiler.build(transformed, directory / f"action-{action}")

                with ThreadPoolExecutor(max_workers=4) as pool:
                    binaries.update(pool.map(build_action, range(1, len(RECIPES) + 1)))
                samples = measure(binaries, 5, 1, rng)
                baseline = statistics.median(samples[0])
                for action, times in samples.items():
                    value = reward(statistics.median(times), baseline, action)
                    transitions.append((number - 1, action, value))
                    writer.writerows((dataset, source.stem, action, i, t, value)
                                     for i, t in enumerate(times))
                stream.flush()
                print(f"[{number}/{len(cases)}] {source.stem}/{dataset}", file=sys.stderr, flush=True)
    matrix = np.stack(features)
    mean, std = matrix.mean(axis=0), matrix.std(axis=0)
    std[std < 0.1] = 1
    observations = np.stack([observation(f, d, mean, std) for f, (_, d) in zip(matrix, cases)])
    indices, actions, rewards = zip(*transitions)
    print(f"DQN: {len(transitions)} measured transitions; {UPDATES} CUDA updates", file=sys.stderr)
    network = fit_dqn(observations[list(indices)], np.asarray(actions), np.asarray(rewards))
    torch = torch_setup()
    torch.save({"network": network.state_dict(), "mean": mean.tolist(), "std": std.tolist()},
               results / "model.pt")
    print(f"Saved {results / 'model.pt'}", file=sys.stderr)


def table(dataset: str, cases: list[dict]) -> str:
    lines = [dataset, "|        | runtime (s, gmean) | codeSize (B, gmean) |",
             "|--------|-------------------:|--------------------:|"]
    for variant in VARIANTS:
        runtime = statistics.geometric_mean(c[variant]["runtime"] for c in cases)
        size = statistics.geometric_mean(c[variant]["codeSize"] for c in cases)
        lines.append(f"| {variant:<6} | {runtime:18.9f} | {size:19.1f} |")
    return "\n".join(lines)


def evaluate(results: Path | None = None, datasets: tuple[str, ...] = DATASETS[1:]) -> None:
    results = RESULTS if results is None else results
    torch = torch_setup()
    checkpoint = torch.load(results / "model.pt", map_location="cpu", weights_only=True)
    network = q_network().eval()
    network.load_state_dict(checkpoint["network"])
    mean, std = np.asarray(checkpoint["mean"]), np.asarray(checkpoint["std"])
    rng = random.Random(SEED)
    stream, writer = csv_writer(results / "evaluation.csv",
                               ("dataset", "kernel", "variant", "action", "round", "runtime_s", "codeSize_B"))
    with stream, tempfile.TemporaryDirectory(prefix="holycc-") as work:
        compiler = Compiler(Path(work))
        for dataset in datasets:
            cases = []
            for source in corpus():
                with tempfile.TemporaryDirectory(dir=work) as case:
                    directory = Path(case)
                    ir = compiler.initial_ir(source, dataset, directory)
                    obs = observation(extract_ir_features(ir.read_text()), dataset, mean, std)
                    with torch.inference_mode():
                        action = int(network(torch.from_numpy(obs)).argmax())
                    selected = compiler.transform(ir, action, directory) if action else ir
                    binaries = {"holycc": compiler.build(selected, directory / "holycc")}
                    for level in range(4):
                        baseline = ir if level == 2 else compiler.initial_ir(source, dataset, directory, level)
                        binaries[f"O{level}"] = compiler.build(baseline, directory / f"O{level}", level)
                    samples = measure(binaries, 15, 2, rng)
                    row = {}
                    for variant in VARIANTS:
                        size = code_size(binaries[variant])
                        row[variant] = {"runtime": statistics.median(samples[variant]), "codeSize": size}
                        writer.writerows((dataset, source.stem, variant, action if variant == "holycc" else "",
                                          i, t, size) for i, t in enumerate(samples[variant]))
                    cases.append(row)
                    stream.flush()
            print(table(dataset, cases), end="\n\n", flush=True)


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("corpus", "actions", "train", "eval"))
    command = cli.parse_args(argv).command
    if command == "corpus":
        print(CORPUS)
        print("\n".join(source.stem for source in corpus()))
    elif command == "actions":
        print(" 0  STOP (O2 IR, O3 codegen)")
        for action, recipe in enumerate(RECIPES, 1):
            print(f"{action:2}  {recipe.name}: {recipe.pipeline} {' '.join(recipe.flags)}")
    elif command == "train":
        train()
    else:
        evaluate()


if __name__ == "__main__":
    main()
