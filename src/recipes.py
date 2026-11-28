"""LLVM pass recipes available to the DQN"""

from dataclasses import dataclass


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
    Recipe("llvm-o3", "default<O3>"),
)
