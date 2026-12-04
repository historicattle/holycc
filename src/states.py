"""LLVM IR features and optimization state"""

import re
import zlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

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


_LABEL = re.compile(r'^([\w.$-]+|"[^"]+"):\s*(?:;.*)?$')
_VECTOR_TYPE = re.compile(r"<\s*(\d+)\s+x\s+")
_INTEGER = re.compile(r"(?<![\w.%!])[-+]?\d+(?![\w.])")
_SUCCESSOR = re.compile(r'label\s+%([\w.$-]+|"[^"]+")')
_SWITCH_TOKEN = re.compile(r'"[^"]*"|;.*|\[|\]')


def extract_ir_features(text: str) -> np.ndarray:
    hist = np.zeros((2, len(OPCODES)))
    bigrams = np.zeros(128)
    s = dict.fromkeys(STRUCTURAL, 0.0)
    inside, previous, block_size = False, None, 0
    order, edges, current = {}, [], "entry"
    switch_cases = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("declare "):
            s["declarations"] += 1
            continue
        if line.startswith("define "):
            inside, previous, block_size = True, None, 0
            s["functions"] += 1
            order, edges, current = {}, [], "entry"
            switch_cases = False
            continue
        if not inside:
            s["globals"] += line.startswith("@")
            continue
        if line == "}":
            s["block_max"] = max(s["block_max"], block_size)
            s["edges"] += len(edges)
            s["backedges"] += sum(
                t in order and order[t] <= order.get(b, 0) for b, t in edges
            )
            inside = False
            continue
        if switch_cases:
            tokens = _SWITCH_TOKEN.findall(line)
            switch_cases = "]" not in tokens
            if tokens and tokens[-1].startswith(";"):
                line = line[: -len(tokens[-1])]
            edges.extend(
                (current, target.strip('"')) for target in _SUCCESSOR.findall(line)
            )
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
            successor_text = instruction
            if opcode == "switch":
                tokens = _SWITCH_TOKEN.findall(instruction)
                switch_cases = "[" in tokens and "]" not in tokens
                if tokens and tokens[-1].startswith(";"):
                    successor_text = instruction[: -len(tokens[-1])]
            edges.extend(
                (current, target.strip('"'))
                for target in _SUCCESSOR.findall(successor_text)
            )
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


def path_features(path):
    return extract_ir_features(path.read_text())


@dataclass
class State:
    ir: Path
    binary: Path
    metrics: dict
    sequence: tuple[int, ...] = ()

    @cached_property
    def features(self) -> np.ndarray:
        return path_features(self.ir)
