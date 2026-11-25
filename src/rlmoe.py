from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

FLAGS = (
    "--no-default-config",
    "-march=raptorlake",
    "-mtune=raptorlake",
    "-fno-fast-math",
    "-ffp-contract=on",
    "-fno-lto",
)
SEED, UPDATES = 7, 20_000
PROCESS_TIMEOUT = 3600


def cpu_groups(allowed):
    groups = {}
    for cpu in allowed:
        topology = Path(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        )
        try:
            siblings = topology.read_text().strip()
        except OSError:
            siblings = str(cpu)
        groups.setdefault(siblings, []).append(cpu)
    return tuple(groups.values())


def benchmark_cores(allowed, groups):
    count = max(1, min(4, len(allowed) // 3))
    return tuple(group[0] for group in groups[:count])


def validate_cores(name, cores, allowed):
    cores = tuple(cores)
    if not cores or len(cores) != len(set(cores)) or not set(cores) <= set(allowed):
        raise ValueError(f"{name} must contain distinct allowed CPU IDs: {allowed}")
    return cores


@dataclass(frozen=True)
class Recipe:
    name: str
    pipeline: str
    flags: tuple[str, ...] = ()


_UNROLL = "function(loop-simplify,lcssa,loop-unroll,instcombine,simplifycfg)"
_VECTOR = "function(loop-simplify,lcssa,loop-vectorize,instcombine,simplifycfg)"
_O0_CLEAN = "sroa,early-cse,instcombine,simplifycfg"
RECIPES = (
    Recipe(
        "loop-interchange",
        "function(loop-simplify,lcssa,loop(loop-interchange),instcombine,simplifycfg)",
        ("-enable-loopinterchange",),
    ),
    Recipe(
        "unroll-max4",
        _UNROLL,
        (
            "-unroll-max-count=4",
            "-unroll-full-max-count=4",
            "-unroll-allow-partial",
            "-unroll-runtime",
        ),
    ),
    Recipe(
        "unroll-max8",
        _UNROLL,
        (
            "-unroll-max-count=8",
            "-unroll-full-max-count=8",
            "-unroll-allow-partial",
            "-unroll-runtime",
        ),
    ),
    Recipe(
        "vector-width4-interleave1",
        _VECTOR,
        ("-force-vector-width=4", "-force-vector-interleave=1"),
    ),
    Recipe(
        "vector-width4-interleave2",
        _VECTOR,
        ("-force-vector-width=4", "-force-vector-interleave=2"),
    ),
    Recipe(
        "vector-width8-interleave1",
        _VECTOR,
        ("-force-vector-width=8", "-force-vector-interleave=1"),
    ),
    Recipe(
        "vector-width8-interleave2",
        _VECTOR,
        ("-force-vector-width=8", "-force-vector-interleave=2"),
    ),
    Recipe(
        "slp-vectorize",
        "function(slp-vectorizer,vector-combine,instcombine,simplifycfg)",
    ),
    Recipe(
        "unroll-and-jam-2",
        "function(loop-simplify,lcssa,loop(loop-unroll-and-jam),instcombine,simplifycfg)",
        ("-enable-unroll-and-jam", "-unroll-and-jam-count=2"),
    ),
    Recipe(
        "distribute-vectorize",
        "function(loop-simplify,lcssa,loop-distribute,loop-vectorize,instcombine,simplifycfg)",
        ("-enable-loop-distribute",),
    ),
    Recipe(
        "licm", "function(loop-simplify,lcssa,loop-mssa(licm),instcombine,simplifycfg)"
    ),
    Recipe(
        "gvn-hoist-sink", "function(gvn-hoist,gvn-sink,gvn,instcombine,simplifycfg)"
    ),
    Recipe("newgvn-cleanup", "function(newgvn,instcombine,adce,simplifycfg)"),
    Recipe("scalar-cleanup", "function(sroa,instcombine,sccp,adce,simplifycfg)"),
    Recipe(
        "aggressive-combine",
        "function(aggressive-instcombine,instcombine,jump-threading,simplifycfg)",
    ),
    Recipe("ssa-memory-cleanup", f"function({_O0_CLEAN},gvn,dse,adce,simplifycfg)"),
    Recipe(
        "ssa-loop-vectorize",
        f"function({_O0_CLEAN},loop-simplify,lcssa,loop(loop-rotate,indvars),"
        "loop-vectorize,instcombine,simplifycfg)",
    ),
    Recipe(
        "ssa-loop-interchange",
        f"function({_O0_CLEAN},loop-simplify,lcssa,loop(loop-rotate,indvars,loop-interchange),"
        "instcombine,simplifycfg)",
    ),
    Recipe(
        "ssa-loop-unroll4",
        f"function({_O0_CLEAN},loop-simplify,lcssa,loop(loop-rotate,indvars),"
        "loop-unroll,instcombine,simplifycfg)",
        ("-unroll-max-count=4", "-unroll-full-max-count=4", "-unroll-allow-partial"),
    ),
    Recipe(
        "ssa-loop-canonicalize",
        f"function({_O0_CLEAN},loop-simplify,lcssa,"
        "loop-mssa(loop-instsimplify,licm,loop-rotate,licm),"
        "loop(indvars,loop-deletion),instcombine,simplifycfg)",
    ),
    Recipe(
        "loop-then-slp-vectorize",
        "function(loop-simplify,lcssa,loop-vectorize,simplifycfg,"
        "slp-vectorizer,vector-combine,instcombine)",
    ),
    Recipe(
        "unroll4-licm-cleanup",
        "function(loop-simplify,lcssa,loop-unroll,"
        "loop-mssa(licm),early-cse,instcombine,simplifycfg)",
        ("-unroll-max-count=4", "-unroll-full-max-count=4", "-unroll-allow-partial"),
    ),
)
OPCODES = (
    "add",
    "addrspacecast",
    "alloca",
    "and",
    "ashr",
    "atomicrmw",
    "bitcast",
    "br",
    "call",
    "callbr",
    "catchpad",
    "catchret",
    "catchswitch",
    "cmpxchg",
    "extractelement",
    "extractvalue",
    "fadd",
    "fcmp",
    "fdiv",
    "fence",
    "fmul",
    "fneg",
    "fpext",
    "fptosi",
    "fptoui",
    "fptrunc",
    "frem",
    "fsub",
    "getelementptr",
    "icmp",
    "indirectbr",
    "insertelement",
    "insertvalue",
    "inttoptr",
    "invoke",
    "landingpad",
    "load",
    "lshr",
    "mul",
    "or",
    "phi",
    "ptrtoint",
    "resume",
    "ret",
    "sdiv",
    "select",
    "sext",
    "shl",
    "shufflevector",
    "srem",
    "store",
    "sub",
    "switch",
    "trunc",
    "udiv",
    "unreachable",
    "urem",
    "va_arg",
    "xor",
    "zext",
    "freeze",
    "sitofp",
    "uitofp",
    "other",
)
OPCODE_INDEX = {name: i for i, name in enumerate(OPCODES)}
STRUCTURAL = [
    "instructions",
    "functions",
    "declarations",
    "blocks",
    "edges",
    "backedges",
    "conditional_branches",
    "returns",
    "calls",
    "intrinsics",
    "phis",
    "allocas",
    "loads",
    "stores",
    "geps",
    "floating",
    "integer",
    "comparisons",
    "casts",
    "vector_instructions",
    "vector_lanes",
    "loop_metadata",
    "memory_bytes",
    "constants",
    "constant_sum",
    "constant_max",
    "block_max",
    "globals",
    "external_calls",
    "selects",
    "divisions",
    "switches",
]
FEATURE_DIM = 2 * len(OPCODES) + len(STRUCTURAL) + 128
OBSERVATION_DIM = FEATURE_DIM + len(RECIPES) + 4 + 8
_LABEL = re.compile(r'^([\w.$-]+|"[^"]+"):\s*(?:;.*)?$')
_VECTOR_TYPE = re.compile(r"<\s*(\d+)\s+x\s+")
_INTEGER = re.compile(r"(?<![\w.%!])[-+]?\d+(?![\w.])")


def extract_ir_features(text: str) -> np.ndarray:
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
            s["backedges"] += sum(
                t in order and order[t] <= order.get(b, 0) for b, t in edges
            )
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
            "returns": opcode == "ret",
            "phis": opcode == "phi",
            "allocas": opcode == "alloca",
            "loads": opcode == "load",
            "stores": opcode == "store",
            "geps": opcode == "getelementptr",
            "floating": opcode.startswith("f") and opcode != "freeze",
            "integer": opcode
            in (
                "add",
                "sub",
                "mul",
                "sdiv",
                "udiv",
                "and",
                "or",
                "xor",
                "shl",
                "lshr",
                "ashr",
            ),
            "comparisons": opcode in ("icmp", "fcmp"),
            "casts": opcode
            in (
                "bitcast",
                "sext",
                "zext",
                "trunc",
                "fpext",
                "fptrunc",
                "sitofp",
                "fptosi",
                "ptrtoint",
                "inttoptr",
            ),
            "selects": opcode == "select",
            "divisions": opcode in ("sdiv", "udiv", "fdiv", "srem", "urem", "frem"),
            "switches": opcode == "switch",
            "loop_metadata": "!llvm.loop" in instruction,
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
                s["memory_bytes"] += (
                    int(bits[1]) / 8 if bits[1] else (8 if bits[2] else 4)
                )
        constants = [
            min(abs(int(n)), 1_000_000_000) for n in _INTEGER.findall(instruction)
        ]
        s["constants"] += len(constants)
        s["constant_sum"] += sum(constants)
        s["constant_max"] = max(s["constant_max"], max(constants, default=0))
    values = np.log1p(np.concatenate((hist.ravel(), list(s.values()), bigrams))).astype(
        np.float32
    )
    values.flags.writeable = False
    return values


def corpus() -> list[Path]:
    return sorted(
        p
        for p in Path(
            "/home/naren/dev/holycc/test/medium/polybench/polybench-c-4.2.1-beta"
        ).rglob("*.c")
        if p.stem == p.parent.name
    )


def _patched_harness(source: str) -> str:
    replacements = {
        r"static\s*\ndouble rtclock\(\)\s*\n\{.*?^\}": r"""static double holycc_cpu_start, holycc_cpu_end;
static double holycc_cpu_now(void)
{
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    perror("getrusage"); exit(1);
  }
  return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1.0e-6
       + usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1.0e-6;
}
static double rtclock(void)
{
  struct timespec tp;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &tp) != 0) {
    perror("clock_gettime"); exit(1);
  }
  return tp.tv_sec + tp.tv_nsec * 1.0e-9;
}""",
        r"^void polybench_timer_start\(\)\s*\n\{.*?^\}": """void polybench_timer_start(void)
{
  polybench_prepare_instruments();
  holycc_cpu_start = holycc_cpu_now();
  polybench_t_start = rtclock();
}""",
        r"^void polybench_timer_stop\(\)\s*\n\{.*?^\}": """void polybench_timer_stop(void)
{
  polybench_t_end = rtclock();
  holycc_cpu_end = holycc_cpu_now();
}""",
        r"^void polybench_timer_print\(\)\s*\n\{.*?^\}": r"""void polybench_timer_print(void)
{
  printf("%.9f\n", polybench_t_end - polybench_t_start);
  fprintf(stderr, "HOLYCC_CPU_SECONDS=%.9f\n", holycc_cpu_end - holycc_cpu_start);
}""",
    }
    for pattern, replacement in replacements.items():
        source, count = re.subn(
            pattern, lambda match: replacement, source, flags=re.MULTILINE | re.DOTALL
        )
        if count != 1:
            raise BuildError(f"unsupported PolyBench harness: {pattern}")
    return source


def _parse_dump(stderr: str) -> dict[str, list[str]]:
    blocks = re.findall(
        r"==BEGIN\s+DUMP_ARRAYS==\s*(.*?)==END\s+DUMP_ARRAYS==", stderr, re.DOTALL
    )
    if (
        len(blocks) != 1
        or len(re.findall(r"==BEGIN\s+DUMP_ARRAYS==", stderr)) != 1
        or len(re.findall(r"==END\s+DUMP_ARRAYS==", stderr)) != 1
    ):
        raise MeasurementError("expected exactly one complete array dump")
    pattern = re.compile(r"begin\s+dump:\s*(\S+)(.*?)end\s+dump:\s*(\S+)", re.DOTALL)
    arrays = {}
    end = 0
    for match in pattern.finditer(blocks[0]):
        name, data, closing = match.groups()
        if blocks[0][end : match.start()].strip() or name != closing or name in arrays:
            raise MeasurementError(f"malformed array dump: {name}")
        tokens = data.split()
        if not tokens:
            raise MeasurementError(f"empty array dump: {name}")
        for token in tokens:
            try:
                value = float(token)
            except ValueError as exc:
                raise MeasurementError(
                    f"non-numeric dump token in {name}: {token}"
                ) from exc
            if not math.isfinite(value):
                raise MeasurementError(f"nonfinite dump token in {name}: {token}")
        arrays[name] = tokens
        end = match.end()
    if not arrays or blocks[0][end:].strip():
        raise MeasurementError("missing/malformed named arrays in dump")
    return arrays


def _compare_dump(
    reference: dict[str, list[str]], candidate: dict[str, list[str]]
) -> str | None:
    if list(reference) != list(candidate):
        return "array names/order differ"
    for name, expected in reference.items():
        actual = candidate[name]
        if len(expected) != len(actual):
            return f"{name}: token counts differ ({len(expected)} vs {len(actual)})"
        for index, (left, right) in enumerate(zip(expected, actual)):
            left_int = re.fullmatch(r"[+-]?\d+", left) is not None
            right_int = re.fullmatch(r"[+-]?\d+", right) is not None
            if left_int or right_int:
                equal = left_int and right_int and int(left) == int(right)
            else:
                a, b = float(left), float(right)
                equal = (
                    math.isfinite(a)
                    and math.isfinite(b)
                    and abs(a - b) <= _ATOL + _RTOL * abs(a)
                )
            if not equal:
                return f"{name}[{index}]: reference={left}, candidate={right}"
    return None


class BuildError(RuntimeError):
    pass


class MeasurementError(RuntimeError):
    pass


@dataclass(frozen=True)
class Program:
    name: str
    source: Path
    utilities: Path


HOLDOUT = ("gemm", "3mm", "floyd-warshall")
_NATIVE_FLAGS = FLAGS[1:]
_RTOL, _ATOL = 1e-5, 1e-2
SCHEMA = "holycc-sequential-dqn-v4"
IR_GROWTH_LIMITS = {"default<O3>": 8, "other": 3}


def digest(value):
    data = (
        value
        if isinstance(value, bytes)
        else json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )
    return hashlib.sha256(data).hexdigest()


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def discover_programs():
    return {
        p.stem: Program(
            p.stem,
            p,
            Path(
                "/home/naren/dev/holycc/test/medium/polybench/polybench-c-4.2.1-beta/utilities"
            ),
        )
        for p in corpus()
    }


class Backend:
    def __init__(
        self, work, core=None, timeout=PROCESS_TIMEOUT, compile_cores=None, seed_level=2
    ):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.core = min(os.sched_getaffinity(0)) if core is None else core
        self.timeout = timeout
        self.seed_level = seed_level
        self.compile_cores = compile_cores
        self._env = dict(os.environ, LC_ALL="C")
        self._counter = itertools.count()
        self._inputs = {}
        self.fingerprint = {
            "schema": SCHEMA,
            "source": _file_digest(Path(__file__)),
            "native_flags": _NATIVE_FLAGS,
            "tools": {
                name: _file_digest(Path("/usr/bin") / name) for name in ("clang", "opt")
            },
            "core": self.core,
            "energy_unit": "CPU seconds (user + system), not joules",
        }
        harness_c = self.work / "polybench.c"
        self.harness = self.work / "polybench.o"
        utilities = Path(
            "/home/naren/dev/holycc/test/medium/polybench/polybench-c-4.2.1-beta/utilities"
        )
        harness_c.write_text(_patched_harness((utilities / "polybench.c").read_text()))
        self._compile(
            [
                "/usr/bin/clang",
                *FLAGS,
                "-O2",
                "-DPOLYBENCH_TIME",
                "-I",
                utilities,
                "-c",
                harness_c,
                "-o",
                self.harness,
            ]
        )

    def _run(
        self, args: Sequence[str], error: type[RuntimeError]
    ) -> subprocess.CompletedProcess[str]:
        command = list(map(str, args))
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._env,
                start_new_session=True,
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise error(f"cannot execute {command[0]}: {exc}") from exc
        try:
            out, err = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise error(
                f"timeout after {self.timeout}s: {shlex.join(command)}"
            ) from exc
        if process.returncode:
            raise error(
                f"exit {process.returncode}: {shlex.join(command)}\n{err[-4000:]}"
            )
        return subprocess.CompletedProcess(command, process.returncode, out, err)

    def sample(self, binary: Path) -> dict:
        result = self._execute(binary)
        times = result.stdout.split()
        markers = re.findall(
            r"^HOLYCC_CPU_SECONDS=(\S+)\s*$", result.stderr, re.MULTILINE
        )
        if len(times) != 1 or len(markers) != 1:
            raise MeasurementError(
                "expected one kernel time and one HOLYCC_CPU_SECONDS marker"
            )
        try:
            elapsed, cpu = float(times[0]), float(markers[0])
        except ValueError as exc:
            raise MeasurementError("non-numeric kernel time/CPU seconds") from exc
        if (
            not math.isfinite(elapsed)
            or elapsed <= 0
            or not math.isfinite(cpu)
            or cpu < 0
        ):
            raise MeasurementError(f"invalid kernel seconds: time={elapsed}, CPU={cpu}")
        return {"time": elapsed, "energy": cpu}

    def _compile(self, args):
        if self.compile_cores:
            args = [
                "/usr/bin/taskset",
                "-c",
                ",".join(map(str, self.compile_cores)),
                *args,
            ]
        return self._run(args, BuildError)

    def _path(self, suffix):
        return self.work / f"build-{next(self._counter)}{suffix}"

    def release(self):
        for path in self.work.iterdir():
            if path.name not in ("polybench.c", "polybench.o"):
                path.unlink()
        self._inputs.clear()

    def initial_ir(self, program, dataset, level=None, dump=False):
        seed = level is None
        level = self.seed_level if seed else level
        path = self._path(".ll")
        self._compile(
            [
                "/usr/bin/clang",
                *FLAGS,
                f"-O{level}",
                *(["-Xclang", "-disable-O0-optnone"] if seed and level == 0 else []),
                f"-D{dataset}_DATASET",
                "-DPOLYBENCH_TIME",
                *(["-DPOLYBENCH_DUMP_ARRAYS"] if dump else []),
                "-I",
                program.utilities,
                "-S",
                "-emit-llvm",
                program.source,
                "-o",
                path,
            ]
        )
        if seed and level == 0:
            text = re.sub(
                r"^attributes #\d+ = \{[^\n]*\}$",
                lambda m: re.sub(r"\b(?:optnone|noinline)\b\s*", "", m[0]),
                path.read_text(),
                flags=re.MULTILINE,
            )
            path.write_text(text)
        root_bytes = path.stat().st_size
        if seed and level == 0:
            reference = self.initial_ir(program, dataset, level=3, dump=dump)
            root_bytes = max(root_bytes, reference.stat().st_size)
        self._inputs[path] = (program.name, dataset, dump, root_bytes)
        return path

    def transform(self, ir, recipe):
        path = self._path(".ll")
        self._compile(
            [
                "/usr/bin/opt",
                "-S",
                "-mcpu=raptorlake",
                "-verify-each",
                f"-passes={recipe.pipeline}",
                *recipe.flags,
                ir,
                "-o",
                path,
            ]
        )
        context = self._inputs[ir]
        growth_reference = (
            context[3] if self.seed_level == 0 else min(context[3], ir.stat().st_size)
        )
        limit = IR_GROWTH_LIMITS.get(recipe.pipeline, IR_GROWTH_LIMITS["other"])
        if path.stat().st_size > limit * growth_reference:
            raise BuildError(f"{recipe.name}: IR exceeds {limit}x size limit")
        self._inputs[path] = context
        return path

    def build(self, program, dataset, ir=None, level=2, dump=False):
        supplied = ir is not None
        ir = ir if supplied else self.initial_ir(program, dataset, level, dump)
        if self._inputs[ir][:3] != (program.name, dataset, dump):
            raise BuildError("IR must have matching program, dataset and dump setting")
        obj, binary = self._path(".o"), self._path("")
        self._compile(
            [
                "/usr/bin/clang",
                *FLAGS,
                f"-O{3 if supplied else level}",
                "-Xclang",
                "-disable-llvm-passes",
                "-c",
                ir,
                "-o",
                obj,
            ]
        )
        self._compile(
            ["/usr/bin/clang", *FLAGS, obj, self.harness, "-lm", "-o", binary]
        )
        return binary

    def _execute(self, binary):
        return self._run(
            ["/usr/bin/taskset", "-c", self.core, binary], MeasurementError
        )

    def measure(self, binary, runs=5, warmups=1):
        if type(runs) is not int or runs < 1 or type(warmups) is not int or warmups < 0:
            raise ValueError("runs must be positive and warmups nonnegative integers")
        for _ in range(warmups):
            self.sample(binary)
        samples = [self.sample(binary) for _ in range(runs)]
        return {
            "time": statistics.median(s["time"] for s in samples),
            "energy": statistics.median(s["energy"] for s in samples),
            "size": binary.stat().st_size,
        }

    def check(self, program, dataset, sequence):
        if any(type(i) is not int or not 0 <= i < len(RECIPES) for i in sequence):
            raise ValueError("sequence must contain zero-based RECIPES indices")
        dumps = {}
        for level in range(4):
            binary = self.build(program, dataset, level=level, dump=True)
            output = self._execute(binary)
            dumps[f"O{level}"] = _parse_dump(output.stderr)
        ir = self.initial_ir(program, dataset, dump=True)
        for i in sequence:
            ir = self.transform(ir, RECIPES[i])
        output = self._execute(self.build(program, dataset, ir=ir, dump=True))
        dumps["HolyCC"] = _parse_dump(output.stderr)
        variants = {}
        for name, arrays in dumps.items():
            reason = _compare_dump(dumps["O0"], arrays)
            variants[name] = {
                "passed": reason is None,
                "reason": reason,
                "arrays": list(arrays),
                "tokens": sum(map(len, arrays.values())),
            }
        return {
            "passed": all(v["passed"] for v in variants.values()),
            "variants": variants,
            "rtol": _RTOL,
            "atol": _ATOL,
        }


def path_features(path):
    return extract_ir_features(path.read_text())


def choose_split(names):
    return sorted(set(names) - set(HOLDOUT)), sorted(set(names) & set(HOLDOUT))


@dataclass(frozen=True)
class Settings:
    datasets: tuple[str, ...] = ("MINI", "SMALL", "MEDIUM", "LARGE")
    max_steps: int = 1
    runs: int = 5
    warmups: int = 1
    seed: int = SEED
    size_weight: float = 0.0
    energy_weight: float = 0.0
    energy_target: float = 1.0
    action_cost: float = 0.002
    seed_level: int = 2


def objective(metrics, baseline, settings):
    value = math.log(metrics["time"] / baseline["time"])
    if settings.size_weight:
        value += settings.size_weight * math.log(metrics["size"] / baseline["size"])
    if settings.energy_weight:
        if baseline["energy"] <= 0:
            raise MeasurementError(
                "CPU-time proxy below resolution; cannot train energy objective"
            )
        value += settings.energy_weight * max(
            0.0, metrics["energy"] / baseline["energy"] - settings.energy_target
        )
    return value


@dataclass
class State:
    ir: Path
    binary: Path
    metrics: dict
    sequence: tuple[int, ...] = ()


class RLMOEEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, backend, programs, settings, mean, std):
        super().__init__()
        self.backend, self.programs, self.settings = backend, programs, settings
        self.mean, self.std = mean, std
        self.cases = [(n, d) for n in sorted(programs) for d in settings.datasets]
        self.n_actions = len(RECIPES) + 1
        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_dim = OBSERVATION_DIM
        self.observation_space = spaces.Box(
            -8.0, 8.0, (self.observation_dim,), np.float32
        )
        self.steps = 0
        self._terminated = True
        self._order = []
        self.worker_rank, self.worker_count = 0, 1

    def initial(self, name, dataset):
        ir = self.backend.initial_ir(self.programs[name], dataset)
        binary = self.backend.build(self.programs[name], dataset, ir=ir)
        return State(
            ir,
            binary,
            self.backend.measure(binary, self.settings.runs, self.settings.warmups),
        )

    def _encode(self, ir, sequence, dataset, metadata):
        counts = np.bincount(sequence, minlength=len(RECIPES)) / self.settings.max_steps
        vector = np.concatenate(
            (
                (path_features(ir) - self.mean) / self.std,
                counts,
                [float(dataset == d) for d in ("MINI", "SMALL", "MEDIUM", "LARGE")],
                metadata,
            )
        )
        return np.clip(vector, -8, 8).astype(np.float32)

    def initial_observation(self, ir, dataset):
        return self._encode(
            ir,
            (),
            dataset,
            [
                0.0,
                0.0,
                0.0,
                0.0,
                self.settings.size_weight,
                self.settings.energy_weight,
                self.settings.energy_target,
                float(path_features(ir)[2 * len(OPCODES)]),
            ],
        )

    def observation(self, state, baseline, dataset):
        s, b = state.metrics, baseline.metrics
        return self._encode(
            state.ir,
            state.sequence,
            dataset,
            [
                len(state.sequence) / self.settings.max_steps,
                math.log(s["time"] / b["time"]),
                math.log(max(s["energy"], 1e-9) / max(b["energy"], 1e-9)),
                math.log(s["size"] / b["size"]),
                self.settings.size_weight,
                self.settings.energy_weight,
                self.settings.energy_target,
                float(path_features(baseline.ir)[2 * len(OPCODES)]),
            ],
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "case" in options:
            self.name, self.dataset = options["case"]
            if (self.name, self.dataset) not in self.cases:
                raise ValueError("case is outside this environment's split")
        else:
            if seed is not None:
                self._order.clear()
            if not self._order:
                self._order = self.np_random.permutation(len(self.cases)).tolist()
            self.name, self.dataset = self.cases[self._order.pop()]
        self.backend.release()
        self.baseline = self.state = self.initial(self.name, self.dataset)
        self.steps, self._terminated = 0, False
        return self.observation(self.state, self.baseline, self.dataset), {}

    def step(self, action, *, prepared=None):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")
        if self._terminated:
            raise RuntimeError("reset is required after episode termination")
        self.steps += 1
        if action == 0:
            next_state, reward, terminated, info = self.state, 0.0, True, {"stop": True}
        else:
            sequence = self.state.sequence + (action - 1,)
            try:
                if isinstance(prepared, BuildError):
                    raise prepared
                if prepared is None:
                    ir = self.backend.transform(self.state.ir, RECIPES[action - 1])
                    binary = self.backend.build(
                        self.programs[self.name], self.dataset, ir=ir
                    )
                else:
                    ir, binary = prepared
                metrics = self.backend.measure(
                    binary, self.settings.runs, self.settings.warmups
                )
                next_state = State(ir, binary, metrics, sequence)
                reward = float(
                    np.clip(
                        10
                        * (
                            objective(
                                self.state.metrics, self.baseline.metrics, self.settings
                            )
                            - objective(metrics, self.baseline.metrics, self.settings)
                            - self.settings.action_cost
                        ),
                        -10,
                        10,
                    )
                )
                terminated = self.steps >= self.settings.max_steps
                info = {"accepted": True}
            except (BuildError, MeasurementError) as error:
                next_state, reward, terminated = self.state, -10.0, True
                info = {"accepted": False, "error": str(error)}
        self.state, self._terminated = next_state, terminated
        return (
            self.observation(self.state, self.baseline, self.dataset),
            reward,
            terminated,
            False,
            info,
        )

    def first_action_grid(self, compile_jobs=1):
        results = []
        shard = grid_shard(
            len(self.programs),
            len(self.settings.datasets),
            self.worker_rank,
            self.worker_count,
        )
        for number, index in enumerate(shard, 1):
            name, dataset = self.cases[index]
            prefix = f"[core {self.backend.core}] {name}/{dataset}"
            print(
                f"{prefix}: case {number}/{len(shard)}, preparing recipes",
                file=sys.stderr,
                flush=True,
            )
            obs, _ = self.reset(options={"case": (name, dataset)})
            root = self.baseline

            def prepare(action):
                try:
                    ir = self.backend.transform(root.ir, RECIPES[action - 1])
                    return action, (
                        ir,
                        self.backend.build(self.programs[name], dataset, ir=ir),
                    )
                except BuildError as error:
                    return action, error

            with ThreadPoolExecutor(max_workers=compile_jobs) as pool:
                prepared = dict(pool.map(prepare, range(1, self.n_actions)))
            transitions = []
            for action in range(self.n_actions):
                self.state, self.steps, self._terminated = root, 0, False
                nxt, reward, done, truncated, info = self.step(
                    action, prepared=prepared.get(action)
                )
                transitions.append((obs, nxt, action, reward, done or truncated, info))
            results.append((index, transitions))
            print(
                f"{prefix}: complete ({number}/{len(shard)} on this core)",
                file=sys.stderr,
                flush=True,
            )
        return results


def make_training_env(
    work, core, timeout, compile_cores, programs, settings, mean, std, rank, workers
):
    os.sched_setaffinity(0, compile_cores)
    backend = Backend(
        work, core, timeout, compile_cores=compile_cores, seed_level=settings.seed_level
    )
    env = RLMOEEnv(backend, programs, settings, mean, std)
    env.worker_rank, env.worker_count = rank, workers
    return env


def grid_shard(programs, sizes, rank, workers):
    return [
        p * sizes + d
        for p in range(programs)
        for d in range(sizes)
        if (p + d) % workers == rank
    ]


def add_grid_replay(replay, grid, workers):
    records = [
        transition
        for _, transitions in sorted(grid, key=lambda row: row[0])
        for transition in transitions
    ]
    padding = (-len(records)) % workers
    if padding:
        records.extend([records[-1]] * padding)
    for start in range(0, len(records), workers):
        obs, nxt, actions, rewards, dones, infos = zip(
            *records[start : start + workers]
        )
        replay.add(
            np.stack(obs),
            np.stack(nxt),
            np.asarray(actions),
            np.asarray(rewards),
            np.asarray(dones),
            list(infos),
        )
    return padding


def normalization(backend, programs, datasets, compile_jobs=1):
    if set(programs) & set(HOLDOUT):
        raise ValueError("held-out kernels must not influence normalization")
    cases = [
        (p, d, level)
        for p in programs.values()
        for d in datasets
        for level in (None, 3)
    ]

    def compile_features(case):
        program, dataset, level = case
        ir = (
            backend.initial_ir(program, dataset)
            if level is None
            else backend.initial_ir(program, dataset, level)
        )
        return path_features(ir)

    with ThreadPoolExecutor(max_workers=compile_jobs) as pool:
        matrix = np.stack(list(pool.map(compile_features, cases)))
    mean, std = matrix.mean(axis=0), matrix.std(axis=0)
    std[std < 0.1] = 1.0
    return mean, std


def corpus_fingerprint(programs):
    files = {
        p
        for program in programs.values()
        for p in (
            program.source,
            *program.source.parent.glob("*.h"),
            *program.utilities.glob("*.[ch]"),
        )
    }
    return digest(
        {
            str(p.relative_to(Path("/home/naren/dev/holycc"))): _file_digest(p)
            for p in sorted(files)
        }
    )


def dqn_class():
    import torch
    from stable_baselines3 import DQN

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    return DQN


def q_ranking(model, observation):
    import torch

    with torch.inference_mode():
        tensor, _ = model.policy.obs_to_tensor(observation)
        values = model.q_net(tensor).cpu().numpy()[0]
    return np.argsort(-values, kind="stable").tolist()


def fit_replay(model, updates, batch_size=128, target_interval=250):
    from stable_baselines3.common.logger import Logger

    model.set_logger(Logger(folder=None, output_formats=[]))
    for start in range(0, updates, target_interval):
        count = min(target_interval, updates - start)
        model.train(gradient_steps=count, batch_size=batch_size)
        model.q_net_target.load_state_dict(model.q_net.state_dict())
        print(
            f"DQN replay updates: {start + count}/{updates}",
            file=sys.stderr,
            flush=True,
        )


def training_args(results=None, **changes):
    allowed = tuple(sorted(os.sched_getaffinity(0)))
    groups = cpu_groups(allowed)
    worker_cores = validate_cores(
        "worker_cores",
        changes.pop("worker_cores", benchmark_cores(allowed, groups)),
        allowed,
    )
    workers = set(worker_cores)
    reserved = {cpu for group in groups if workers.intersection(group) for cpu in group}
    compile_cores = (
        tuple(cpu for cpu in allowed if cpu not in reserved)
        or tuple(cpu for cpu in allowed if cpu not in workers)
        or allowed
    )
    compile_cores = validate_cores(
        "compile_cores", changes.pop("compile_cores", compile_cores), allowed
    )
    values = {
        "out": Path(results)
        if results is not None
        else Path("/home/naren/dev/holycc/results"),
        "datasets": ["MINI", "SMALL", "MEDIUM", "LARGE"],
        "max_steps": 1,
        "runs": 5,
        "warmups": 1,
        "seed": SEED,
        "size_weight": 0.0,
        "energy_weight": 0.0,
        "energy_target": 1.0,
        "timesteps": UPDATES,
        "prefill": True,
        "core": worker_cores[0],
        "timeout": PROCESS_TIMEOUT,
        "device": "cuda",
        "learning_starts": 128,
        "seed_level": 0,
        "offline_one_step": True,
        "worker_cores": worker_cores,
        "compile_jobs": 2,
        "compile_cores": compile_cores,
    }
    return argparse.Namespace(**(values | changes))


def evaluation_args(results=None, datasets=("SMALL", "MEDIUM", "LARGE"), **changes):
    allowed = tuple(sorted(os.sched_getaffinity(0)))
    default_cores = benchmark_cores(allowed, cpu_groups(allowed))
    core = changes.pop("core", None)
    if core is not None and len(default_cores) == 1:
        default_cores = (core,)
    eval_cores = validate_cores(
        "eval_cores", changes.pop("eval_cores", default_cores), allowed
    )
    core = (
        eval_cores[0]
        if core is None or len(eval_cores) == 1
        else validate_cores("core", (core,), allowed)[0]
    )
    results = (
        Path(results) if results is not None else Path("/home/naren/dev/holycc/results")
    )
    values = {
        "model": results / "model.zip",
        "out": results / "evaluation.json",
        "datasets": list(datasets),
        "split": "heldout",
        "programs": None,
        "repeats": 15,
        "warmups": 2,
        "seed": SEED,
        "resume": False,
        "search_budget": 0,
        "eval_cores": eval_cores,
        "tune_repeats": 5,
        "min_gain": 0.02,
        "core": core,
        "timeout": PROCESS_TIMEOUT,
    }
    return argparse.Namespace(**(values | changes))


def train(args=None):
    args = args if isinstance(args, argparse.Namespace) else training_args(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "model.zip").exists():
        raise ValueError("checkpoint already exists; choose a new output directory")
    all_programs = discover_programs()
    train_names, heldout = choose_split(list(all_programs))
    programs = {n: all_programs[n] for n in train_names}
    settings = Settings(
        tuple(args.datasets),
        args.max_steps,
        args.runs,
        args.warmups,
        args.seed,
        args.size_weight,
        args.energy_weight,
        args.energy_target,
        seed_level=args.seed_level,
    )
    workers = len(args.worker_cores)
    compile_jobs = min(args.compile_jobs, max(1, len(args.compile_cores) // workers))
    with (
        tempfile.TemporaryDirectory(prefix="holycc-train-") as work,
        ExitStack() as stack,
    ):
        original_affinity = os.sched_getaffinity(0)
        backend = Backend(
            Path(work) / "normalization",
            args.core,
            args.timeout,
            seed_level=settings.seed_level,
        )
        mean, std = normalization(
            backend,
            programs,
            settings.datasets,
            compile_jobs=len(original_affinity),
        )
        backend.release()
        os.sched_setaffinity(0, args.compile_cores)
        stack.callback(os.sched_setaffinity, 0, original_affinity)
        backend.compile_cores = args.compile_cores
        if workers == 1:
            backend.core = args.worker_cores[0]
            env = RLMOEEnv(backend, programs, settings, mean, std)
        else:
            from stable_baselines3.common.vec_env import SubprocVecEnv

            env = SubprocVecEnv(
                [
                    partial(
                        make_training_env,
                        Path(work) / f"worker-{rank}",
                        core,
                        args.timeout,
                        args.compile_cores,
                        programs,
                        settings,
                        mean,
                        std,
                        rank,
                        workers,
                    )
                    for rank, core in enumerate(args.worker_cores)
                ],
                start_method="forkserver",
            )
        stack.callback(env.close)
        DQN = dqn_class()
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=args.learning_starts,
            batch_size=128,
            gamma=1.0,
            train_freq=1,
            gradient_steps=-1,
            target_update_interval=250,
            exploration_fraction=0.7,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            policy_kwargs={
                "net_arch": [256, 256],
                "optimizer_kwargs": {"fused": args.device == "cuda"},
            },
            seed=args.seed,
            device=args.device,
            verbose=0,
        )
        padding = 0
        if args.prefill:
            if workers == 1:
                grid = env.first_action_grid(compile_jobs=compile_jobs)
            else:
                shards = env.env_method("first_action_grid", compile_jobs=compile_jobs)
                grid = [case for shard in shards for case in shard]
                del shards
            padding = add_grid_replay(model.replay_buffer, grid, workers)
            del grid
        offline = args.offline_one_step and settings.max_steps == 1 and args.prefill
        mode = "offline-contextual" if offline else "online-sequential"
        print(
            f"DQN: mode={mode}, budget={args.timesteps}, seed=O{settings.seed_level}, "
            f"device={args.device}, benchmark cores={args.worker_cores}",
            file=sys.stderr,
            flush=True,
        )
        if offline:
            fit_replay(model, args.timesteps)
        else:
            model.learn(total_timesteps=args.timesteps)
        model.save(args.out / "model.zip")
        manifest = {
            "schema": SCHEMA,
            "recipes": [asdict(r) for r in RECIPES],
            "backend": backend.fingerprint,
            "corpus": corpus_fingerprint(all_programs),
            "settings": asdict(settings),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "training_programs": train_names,
            "heldout_programs": heldout,
            "timesteps": int(model.num_timesteps),
            "requested_budget": args.timesteps,
            "budget_unit": "gradient_updates" if offline else "online_transitions",
            "training_mode": mode,
            "net_arch": [256, 256],
            "prefill_transitions": len(programs)
            * len(settings.datasets)
            * (len(RECIPES) + 1)
            if args.prefill
            else 0,
            "replay_padding": padding,
            "training_cores": list(args.worker_cores),
            "compile_cores": list(args.compile_cores),
            "compile_jobs_per_worker": compile_jobs,
            "gradient_steps": -1,
            "online_transitions": int(model.num_timesteps),
            "learning_updates": int(model._n_updates),
            "training_measurement_mode": "parallel independent physical cores"
            if workers > 1
            else "serial",
            "model_sha256": _file_digest(args.out / "model.zip"),
        }
        json_dump(args.out / "manifest.json", manifest)
    print(f"Saved {args.out / 'model.zip'}", file=sys.stderr)


def checkpoint_backend_compatible(saved, current):
    current = json.loads(json.dumps(current))
    # The evaluation resume signature still uses the full timing configuration.
    saved = saved.copy()
    saved.pop("core", None)
    current.pop("core", None)
    return saved == current


def load_agent(path, backend, programs):
    model_path = path / "model.zip" if path.is_dir() else path
    manifest = json.loads((model_path.parent / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA or manifest["recipes"] != json.loads(
        json.dumps([asdict(r) for r in RECIPES])
    ):
        raise ValueError("checkpoint feature/action schema changed; retrain")
    if not checkpoint_backend_compatible(
        manifest["backend"], backend.fingerprint
    ) or manifest["corpus"] != corpus_fingerprint(programs):
        raise ValueError(
            "checkpoint compiler, corpus or implementation changed; retrain"
        )
    if manifest["model_sha256"] != _file_digest(model_path):
        raise ValueError("checkpoint model integrity mismatch")
    settings = Settings(
        **(manifest["settings"] | {"datasets": tuple(manifest["settings"]["datasets"])})
    )
    backend.seed_level = settings.seed_level
    model = dqn_class().load(model_path, device="cpu")
    if (
        model.observation_space.shape != (OBSERVATION_DIM,)
        or model.action_space.n != len(RECIPES) + 1
    ):
        raise ValueError("checkpoint observation/action dimensions changed; retrain")
    return (
        model,
        manifest,
        settings,
        np.asarray(manifest["mean"]),
        np.asarray(manifest["std"]),
    )


def policy_rollout(model, env, name, dataset):
    if env.settings.max_steps == 1:
        ir = env.backend.initial_ir(env.programs[name], dataset)
        action = q_ranking(model, env.initial_observation(ir, dataset))[0]
        return () if action == 0 else (action - 1,)
    obs, _ = env.reset(options={"case": (name, dataset)})
    sequence = []
    for step in range(env.settings.max_steps):
        action = q_ranking(model, obs)[0]
        if action == 0:
            break
        sequence.append(action - 1)
        if step + 1 < env.settings.max_steps:
            obs, _, done, _, info = env.step(action)
            if not info.get("accepted", False):
                raise BuildError(f"DQN selected rejected action: {info.get('error')}")
            if done:
                break
    return tuple(sequence)


def sequence_binary(backend, program, dataset, sequence):
    ir = backend.initial_ir(program, dataset)
    for index in sequence:
        ir = backend.transform(ir, RECIPES[index])
    return backend.build(program, dataset, ir=ir)


def interleaved(
    backend, binaries, rounds, warmups, rng, *, previous=None, on_round=None
):
    samples = previous if previous is not None else {key: [] for key in binaries}
    if (
        set(samples) != set(binaries)
        or len({len(rows) for rows in samples.values()}) != 1
    ):
        raise ValueError(
            "resumed samples must contain aligned rounds for the same variants"
        )
    completed = len(next(iter(samples.values())))
    if completed > rounds:
        raise ValueError("resumed samples exceed requested measurement rounds")
    if completed == rounds:
        return samples
    for _ in range(warmups):
        keys = list(binaries)
        rng.shuffle(keys)
        for key in keys:
            backend.sample(binaries[key])
    for _ in range(completed):
        keys = list(binaries)
        rng.shuffle(keys)
    for _ in range(completed, rounds):
        keys = list(binaries)
        rng.shuffle(keys)
        batch = {key: backend.sample(binaries[key]) for key in keys}
        for key, value in batch.items():
            samples[key].append(value)
        if on_round is not None:
            on_round(samples)
    return samples


def parallel_interleaved(
    backend, binaries, rounds, warmups, seed, cores, *, previous=None, on_round=None
):
    samples = previous if previous is not None else {key: [] for key in binaries}
    if (
        set(samples) != set(binaries)
        or len({len(rows) for rows in samples.values()}) != 1
    ):
        raise ValueError(
            "parallel samples must contain aligned rounds for the same variants"
        )
    completed = len(next(iter(samples.values())))
    width = len(cores)
    if completed > rounds or (completed < rounds and completed % width):
        raise ValueError("parallel resume requires complete measurement waves")
    for rows in samples.values():
        for i, row in enumerate(rows):
            if row.get("core") != cores[i % width] or row.get("wave") != i // width:
                raise ValueError(
                    "cannot mix serial timings or different core assignments into parallel rounds"
                )
    if completed == rounds:
        return samples
    workers = []
    for core in cores[: min(width, rounds - completed)]:
        worker = copy.copy(backend)
        worker.core = core
        workers.append(worker)

    def run_round(worker, index, warm=False):
        keys = list(binaries)
        rng = random.Random(
            int(digest([seed, "warmup" if warm else "round", index])[:16], 16)
        )
        rng.shuffle(keys)
        return {
            key: worker.sample(binaries[key])
            | {"core": worker.core, "wave": index // width}
            for key in keys
        }

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        for warmup in range(warmups):
            futures = [
                pool.submit(run_round, worker, warmup * width + i, True)
                for i, worker in enumerate(workers)
            ]
            for future in futures:
                future.result()
        for start in range(completed, rounds, width):
            indexes = range(start, min(start + width, rounds))
            futures = [pool.submit(run_round, workers[i % width], i) for i in indexes]
            batches = [future.result() for future in futures]
            for batch in batches:
                for key in binaries:
                    samples[key].append(batch[key])
            if on_round is not None:
                on_round(samples)
    return samples


def tune(model, env, program, dataset, policy, args, rng):
    ir = env.backend.initial_ir(program, dataset)
    ranked = [
        () if a == 0 else (a - 1,)
        for a in q_ranking(model, env.initial_observation(ir, dataset))
    ]
    candidates = list(dict.fromkeys([policy, (), (0,), *ranked]))[: args.search_budget]
    binaries, rejected = {}, []
    for sequence in candidates:
        try:
            binaries[sequence] = sequence_binary(
                env.backend, program, dataset, sequence
            )
        except BuildError as error:
            rejected.append({"sequence": sequence, "reason": str(error)})
    if policy not in binaries:
        raise BuildError("DQN-only recipe failed; refusing to hide behind a fallback")
    samples = interleaved(env.backend, binaries, args.tune_repeats, 1, rng)
    metrics = {
        key: {
            "time": statistics.median(s["time"] for s in rows),
            "energy": statistics.median(s["energy"] for s in rows),
            "size": binaries[key].stat().st_size,
        }
        for key, rows in samples.items()
    }
    reference = metrics[()] if () in metrics else metrics[policy]
    scores = {
        key: objective(value, reference, env.settings) for key, value in metrics.items()
    }
    best = min(scores, key=scores.__getitem__)
    if () in scores and scores[()] - scores[best] < math.log1p(args.min_gain):
        best = ()
    return best, {
        "candidate_count": len(binaries),
        "rejected": rejected,
        "samples": [
            {"sequence": key, "samples": rows} for key, rows in samples.items()
        ],
        "min_gain": args.min_gain,
    }


def evaluate(args=None, datasets=("SMALL", "MEDIUM", "LARGE")):
    args = (
        args
        if isinstance(args, argparse.Namespace)
        else evaluation_args(args, datasets)
    )
    if args.out.exists():
        raise ValueError(f"report already exists: {args.out}")
    partial = args.out.with_suffix(".partial.json")
    if partial.exists() and not args.resume:
        raise ValueError(
            f"partial report exists: {partial}; use --resume through evaluation_args(resume=True)"
        )
    parallel = len(args.eval_cores) > 1
    available_cpus = len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="holycc-eval-") as work:
        backend = Backend(
            Path(work),
            args.core if parallel else args.eval_cores[0],
            args.timeout,
        )
        programs = discover_programs()
        model, manifest, settings, mean, std = load_agent(args.model, backend, programs)
        train_names, heldout = choose_split(list(programs))
        allowed = {"train": train_names, "heldout": heldout, "all": sorted(programs)}[
            args.split
        ]
        selected = args.programs if args.programs is not None else allowed
        if not selected or not set(selected) <= set(allowed):
            raise ValueError("programs must belong to the selected --split")
        signature = digest(
            dict(
                model=manifest["model_sha256"],
                backend=backend.fingerprint,
                programs=selected,
                datasets=args.datasets,
                repeats=args.repeats,
                warmups=args.warmups,
                search_budget=args.search_budget,
                tune_repeats=args.tune_repeats,
                min_gain=args.min_gain,
                seed=args.seed,
                **(
                    {
                        "measurement_protocol": "parallel-rounds",
                        "eval_cores": list(args.eval_cores),
                    }
                    if parallel
                    else {}
                ),
            )
        )
        progress = (
            json.loads(partial.read_text())
            if partial.exists()
            else {
                "signature": signature,
                "cases": [],
                "active": None,
            }
        )
        if progress["signature"] != signature:
            raise ValueError(
                "partial report incompatible with this exact evaluation request"
            )
        env = RLMOEEnv(backend, {n: programs[n] for n in selected}, settings, mean, std)
        completed = {(c["program"], c["dataset"]) for c in progress["cases"]}
        for name in selected:
            program = programs[name]
            for dataset in args.datasets:
                if (name, dataset) in completed:
                    continue
                case_seed = int(digest([args.seed, name, dataset])[:16], 16)
                rng = random.Random(case_seed)
                active = progress["active"]
                if active is None:
                    policy = policy_rollout(model, env, name, dataset)
                    sequence, tuning = (
                        tune(model, env, program, dataset, policy, args, rng)
                        if args.search_budget
                        else (policy, None)
                    )
                    correctness = backend.check(program, dataset, sequence)
                    if policy != sequence:
                        correctness["policy"] = backend.check(program, dataset, policy)
                        correctness["passed"] = (
                            correctness["passed"] and correctness["policy"]["passed"]
                        )
                    active = {
                        "program": name,
                        "dataset": dataset,
                        "policy": list(policy),
                        "sequence": list(sequence),
                        "tuning": tuning,
                        "samples": {n: [] for n in _VARIANTS},
                        "correctness": correctness,
                    }
                    progress["active"] = active
                    json_dump(partial, progress)
                if (active["program"], active["dataset"]) != (name, dataset):
                    raise ValueError("partial active case is out of order")
                policy, sequence = tuple(active["policy"]), tuple(active["sequence"])

                def build_variant(name):
                    if name.startswith("O"):
                        return backend.build(program, dataset, level=int(name[1:]))
                    return sequence_binary(
                        backend,
                        program,
                        dataset,
                        sequence,
                    )

                names = list(_VARIANTS)
                with ThreadPoolExecutor(
                    max_workers=min(len(names), available_cpus)
                ) as pool:
                    binaries = dict(zip(names, pool.map(build_variant, names)))

                def checkpoint_rounds(_):
                    json_dump(partial, progress)
                    print(
                        f"[eval {name}/{dataset}] {len(active['samples']['HolyCC'])}/{args.repeats} rounds "
                        f"on cores {args.eval_cores}",
                        file=sys.stderr,
                        flush=True,
                    )

                try:
                    if parallel:
                        parallel_interleaved(
                            backend,
                            binaries,
                            args.repeats,
                            args.warmups,
                            case_seed,
                            args.eval_cores,
                            previous=active["samples"],
                            on_round=checkpoint_rounds,
                        )
                    else:
                        interleaved(
                            backend,
                            binaries,
                            args.repeats,
                            args.warmups,
                            random.Random(case_seed),
                            previous=active["samples"],
                            on_round=checkpoint_rounds,
                        )
                finally:
                    json_dump(partial, progress)
                row = {
                    "program": name,
                    "dataset": dataset,
                    "samples": active["samples"],
                    "correctness": active["correctness"],
                    "tuning": active["tuning"],
                    "sequence": [RECIPES[i].name for i in sequence],
                    "policy_sequence": [RECIPES[i].name for i in policy],
                    "sizes": {
                        key: binary.stat().st_size for key, binary in binaries.items()
                    },
                }
                progress["cases"].append(row)
                progress["active"] = None
                json_dump(partial, progress)
        failures = [
            f"{c['program']}/{c['dataset']}"
            for c in progress["cases"]
            if not c["correctness"]["passed"]
        ]
        if failures:
            raise MeasurementError(
                "numerical correctness checks failed: " + ", ".join(failures)
            )
        for dataset in args.datasets:
            rows = [c for c in progress["cases"] if c["dataset"] == dataset]
            print(
                table(
                    dataset,
                    [
                        {
                            v: {
                                "runtime": statistics.median(
                                    s["time"]
                                    for s in c["samples"][
                                        "HolyCC" if v == "holycc" else v
                                    ]
                                ),
                                "codeSize": c["sizes"][
                                    "HolyCC" if v == "holycc" else v
                                ],
                            }
                            for v in ("O0", "O1", "O2", "O3", "holycc")
                        }
                        for c in rows
                    ],
                ),
                end="\n\n",
            )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("corpus", "actions", "train", "eval"))
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "corpus":
            print(
                Path(
                    "/home/naren/dev/holycc/test/medium/polybench/polybench-c-4.2.1-beta"
                )
            )
            print("\n".join(p.stem for p in corpus()))
        elif args.command == "actions":
            print(" 0  STOP (seed IR, O3 codegen)")
            for action, recipe in enumerate(RECIPES, 1):
                print(
                    f"{action:2}  {recipe.name}: {recipe.pipeline} {' '.join(recipe.flags)}"
                )
        elif args.command == "train":
            train()
        else:
            evaluate()
    except (BuildError, MeasurementError, ValueError) as error:
        parser().exit(1, f"holycc: {error}\n")


def table(dataset: str, cases: list[dict]) -> str:
    lines = [
        dataset,
        "|        |            runtime |            codeSize |",
        "|--------|-------------------:|--------------------:|",
    ]
    for variant in ("O0", "O1", "O2", "O3", "holycc"):
        runtime = statistics.geometric_mean(c[variant]["runtime"] for c in cases)
        size = statistics.geometric_mean(c[variant]["codeSize"] for c in cases)
        lines.append(f"| {variant:<6} | {runtime:18.9f} | {size:19.1f} |")
    return "\n".join(lines)


_VARIANTS = ("O0", "O1", "O2", "O3", "HolyCC")


if __name__ == "__main__":
    main()
