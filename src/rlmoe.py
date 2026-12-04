from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import TypedDict

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from recipes import RECIPES
from states import FEATURE_DIM, OPCODES, State, path_features

FLAGS = (
    "--no-default-config",
    "-march=raptorlake",
    "-mtune=raptorlake",
    "-fno-fast-math",
    "-ffp-contract=on",
    "-fno-lto",
)
SEED, UPDATES = 7, 20_000
ONLINE_TIMESTEPS = 432
PROCESS_TIMEOUT = 3600
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLYBENCH_ROOT = PROJECT_ROOT / "test/medium/polybench/polybench-c-4.2.1-beta"
POLYBENCH_UTILITIES = POLYBENCH_ROOT / "utilities"
RESULTS_ROOT = PROJECT_ROOT / "results"
TIMER_SOURCE = Path(__file__).with_name("timer.c")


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


OBSERVATION_DIM = FEATURE_DIM + len(RECIPES) + 4 + 8


def corpus() -> list[Path]:
    return sorted(p for p in POLYBENCH_ROOT.rglob("*.c") if p.stem == p.parent.name)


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
    return {p.stem: Program(p.stem, p, POLYBENCH_UTILITIES) for p in corpus()}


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
        self.tools = {}
        for name in ("clang", "opt"):
            path = shutil.which(f"{name}-23") or shutil.which(name)
            if path is None:
                raise BuildError(f"{name} was not found on PATH")
            self.tools[name] = Path(path).absolute()
        self.fingerprint = {
            "schema": SCHEMA,
            "source": digest(
                [
                    _file_digest(path)
                    for path in (
                        Path(__file__),
                        Path(__file__).with_name("recipes.py"),
                        Path(__file__).with_name("states.py"),
                        TIMER_SOURCE,
                    )
                ]
            ),
            "native_flags": _NATIVE_FLAGS,
            "tools": {name: _file_digest(path) for name, path in self.tools.items()},
            "core": self.core,
            "energy_unit": "CPU seconds (user + system), not joules",
        }
        self.harness = self.work / "polybench.o"
        self.timer = self.work / "timer.o"
        compile_harness = [
            self.tools["clang"],
            *FLAGS,
            "-O2",
            "-DPOLYBENCH_TIME",
            "-I",
            POLYBENCH_UTILITIES,
            "-c",
        ]
        self._compile(
            [
                *compile_harness,
                "-Dpolybench_timer_start=polybench_stock_timer_start",
                "-Dpolybench_timer_stop=polybench_stock_timer_stop",
                "-Dpolybench_timer_print=polybench_stock_timer_print",
                POLYBENCH_UTILITIES / "polybench.c",
                "-o",
                self.harness,
            ]
        )
        self._compile([*compile_harness, TIMER_SOURCE, "-o", self.timer])

    def _run(
        self, args: Sequence[str | int | os.PathLike[str]], error: type[RuntimeError]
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
                "taskset",
                "-c",
                ",".join(map(str, self.compile_cores)),
                *args,
            ]
        return self._run(args, BuildError)

    def _path(self, suffix):
        return self.work / f"build-{next(self._counter)}{suffix}"

    def release(self):
        for path in self.work.iterdir():
            if path not in (self.harness, self.timer):
                path.unlink()
        self._inputs.clear()

    def initial_ir(self, program, dataset, level=None, dump=False):
        seed = level is None
        level = self.seed_level if seed else level
        path = self._path(".ll")
        self._compile(
            [
                self.tools["clang"],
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
                self.tools["opt"],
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
                self.tools["clang"],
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
            [
                self.tools["clang"],
                *FLAGS,
                obj,
                self.harness,
                self.timer,
                "-lm",
                "-o",
                binary,
            ]
        )
        return binary

    def _execute(self, binary):
        return self._run(["taskset", "-c", self.core, binary], MeasurementError)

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


def choose_split(names):
    return sorted(set(names) - set(HOLDOUT)), sorted(set(names) & set(HOLDOUT))


@dataclass(frozen=True)
class Settings:
    datasets: tuple[str, ...] = ("MINI", "SMALL", "MEDIUM", "LARGE")
    max_steps: int = 2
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

    def _encode(self, features, sequence, dataset, metadata):
        counts = np.bincount(sequence, minlength=len(RECIPES)) / self.settings.max_steps
        vector = np.concatenate(
            (
                (features - self.mean) / self.std,
                counts,
                [float(dataset == d) for d in ("MINI", "SMALL", "MEDIUM", "LARGE")],
                metadata,
            )
        )
        return np.clip(vector, -8, 8).astype(np.float32)

    def initial_observation(self, ir, dataset):
        features = path_features(ir)
        return self._encode(
            features,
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
                float(features[2 * len(OPCODES)]),
            ],
        )

    def observation(self, state, baseline, dataset):
        s, b = state.metrics, baseline.metrics
        return self._encode(
            state.features,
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
                float(baseline.features[2 * len(OPCODES)]),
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
        """Measure all actions at the start and after the two best first recipes."""
        results = []
        actions = range(self.n_actions)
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

            def prepare(state, action):
                try:
                    ir = self.backend.transform(state.ir, RECIPES[action - 1])
                    return action, (
                        ir,
                        self.backend.build(self.programs[name], dataset, ir=ir),
                    )
                except BuildError as error:
                    return action, error

            def measure_actions(pool, state, observation, steps, actions):
                prepared = dict(
                    pool.map(partial(prepare, state), (a for a in actions if a))
                )
                for action in actions:
                    self.state, self.steps, self._terminated = state, steps, False
                    nxt, reward, done, truncated, info = self.step(
                        action, prepared=prepared.get(action)
                    )
                    yield (
                        self.state,
                        (observation, nxt, action, reward, done or truncated, info),
                    )

            transitions = []
            prefixes = []
            with ThreadPoolExecutor(max_workers=compile_jobs) as pool:
                for state, transition in measure_actions(pool, root, obs, 0, actions):
                    transitions.append(transition)
                    if self.settings.max_steps == 2 and transition[-1].get("accepted"):
                        score = objective(state.metrics, root.metrics, self.settings)
                        prefixes.append((score, state, transition[1]))
                for _, state, observation in sorted(prefixes, key=lambda row: row[0])[
                    :2
                ]:
                    print(
                        f"{prefix}: measuring second actions after "
                        f"{RECIPES[state.sequence[0]].name}",
                        file=sys.stderr,
                        flush=True,
                    )
                    transitions.extend(
                        transition
                        for _, transition in measure_actions(
                            pool, state, observation, 1, actions
                        )
                    )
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
        {str(p.relative_to(PROJECT_ROOT)): _file_digest(p) for p in sorted(files)}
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
    max_steps = changes.pop("max_steps", Settings.max_steps)
    offline = (
        changes.get("offline_one_step", True)
        and max_steps == 1
        and changes.get("prefill", True)
    )
    values = {
        "out": Path(results) if results is not None else RESULTS_ROOT,
        "datasets": ["MINI", "SMALL", "MEDIUM", "LARGE"],
        "max_steps": max_steps,
        "runs": 5,
        "warmups": 1,
        "seed": SEED,
        "size_weight": 0.0,
        "energy_weight": 0.0,
        "energy_target": 1.0,
        "timesteps": UPDATES if offline else ONLINE_TIMESTEPS,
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
    results = Path(results) if results is not None else RESULTS_ROOT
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
    offline = args.offline_one_step and settings.max_steps == 1 and args.prefill
    mode = "offline-contextual" if offline else "online-sequential"
    print(
        f"DQN: mode={mode}, max_steps={settings.max_steps}, budget={args.timesteps}, "
        f"datasets={', '.join(settings.datasets)}, seed=O{settings.seed_level}, "
        f"device={args.device}, benchmark cores={args.worker_cores}",
        file=sys.stderr,
        flush=True,
    )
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
        prefill_transitions = second_step_transitions = 0
        if args.prefill:
            if isinstance(env, RLMOEEnv):
                grid = env.first_action_grid(compile_jobs=compile_jobs)
            else:
                shards = env.env_method("first_action_grid", compile_jobs=compile_jobs)
                grid = [case for shard in shards for case in shard]
                del shards
            prefill_transitions = sum(len(rows) for _, rows in grid)
            second_step_transitions = prefill_transitions - len(grid) * (
                len(RECIPES) + 1
            )
            print(
                f"DQN replay prefill: {prefill_transitions} transitions, "
                f"{second_step_transitions} after the first recipe",
                file=sys.stderr,
                flush=True,
            )
            padding = add_grid_replay(model.replay_buffer, grid, workers)
            del grid
        if offline:
            fit_replay(model, args.timesteps)
        else:
            print("DQN: starting online training", file=sys.stderr, flush=True)
            interval = max(workers, args.timesteps // 10)

            def log_online_progress(_locals, _globals):
                completed = model.num_timesteps
                if completed % interval < workers or completed >= args.timesteps:
                    print(
                        f"DQN online transitions: {completed}/{args.timesteps}",
                        file=sys.stderr,
                        flush=True,
                    )
                return True

            model.learn(total_timesteps=args.timesteps, callback=log_online_progress)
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
            "prefill_transitions": prefill_transitions,
            "prefill_second_step_transitions": second_step_transitions,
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


class EvaluationCase(TypedDict):
    program: str
    dataset: str
    samples: dict[str, list[dict[str, float]]]
    correctness: Mapping[str, object]
    tuning: Mapping[str, object] | None


class ActiveEvaluationCase(EvaluationCase):
    policy: list[int]
    sequence: list[int]


class CompletedEvaluationCase(EvaluationCase):
    sequence: list[str]
    policy_sequence: list[str]
    sizes: dict[str, int]


class EvaluationProgress(TypedDict):
    signature: str
    cases: list[CompletedEvaluationCase]
    active: ActiveEvaluationCase | None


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
        progress: EvaluationProgress = (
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
        eval_settings = replace(settings, datasets=tuple(args.datasets))
        env = RLMOEEnv(
            backend, {n: programs[n] for n in selected}, eval_settings, mean, std
        )
        completed = {(c["program"], c["dataset"]) for c in progress["cases"]}
        for name in selected:
            program = programs[name]
            for dataset in args.datasets:
                if (name, dataset) in completed:
                    continue
                case_seed = int(digest([args.seed, name, dataset])[:16], 16)
                rng = random.Random(case_seed)
                active: ActiveEvaluationCase | None = progress["active"]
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
                row: CompletedEvaluationCase = {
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
        json_dump(partial, progress)
        partial.replace(args.out)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("corpus", "actions", "train", "eval"))
    cli.add_argument(
        "--dataset",
        action="append",
        choices=(*Settings.datasets, "EXTRALARGE"),
        help="evaluation dataset size (repeat to evaluate multiple sizes)",
    )
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.dataset and args.command != "eval":
        cli.error("--dataset is only available with eval")
    try:
        if args.command == "corpus":
            print(POLYBENCH_ROOT)
            print("\n".join(p.stem for p in corpus()))
        elif args.command == "actions":
            print(" 0  STOP (seed IR, O3 codegen)")
            for action, recipe in enumerate(RECIPES, 1):
                print(
                    f"{action:2}  {recipe.name}: {recipe.pipeline} {' '.join(recipe.flags)}"
                )
        elif args.command == "train":
            train()
        elif args.dataset:
            evaluate(datasets=tuple(args.dataset))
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
