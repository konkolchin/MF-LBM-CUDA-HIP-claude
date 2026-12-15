"""The pre-registered forecast of one port level: Amdahl bound, traffic roofline, go or no-go.

Design: docs/superpowers/specs/2026-12-09-port-levels-l2-l3-design.md section 4; contract
contracts/forecast.v1.json; plan task P6.

A forecast is made from the previous milestone's profile (profile.v1), before the level starts:

  * the Amdahl bound over the time the level can touch, as built: own kernels at L3; L2 also
    tunes library calls and init/compile (caches, launch). Copies and CPU-side work are never
    counted. bound = wall / (wall - addressable). Since the owner's 2026-12-15 decision ("L3 is
    not to be narrowed") L3 may change any code the frozen reference judge passes, copies, the
    host pipeline and the algorithm too, so this bound (and the no-traffic-signal no-go below)
    understates L3; under attempt: always (the owner's 2026-12-11 setting) the L3 forecast is
    calibration, not a gate.
  * the traffic roofline of every hot own kernel (share >= HOT_SHARE): actual bytes against the
    compulsory bytes the agent states with a formula, and achieved against peak bandwidth. A
    kernel with ratio = actual / compulsory can at best fall to time / ratio. At L3 the upper
    bound is wall / (wall - sum of those savings), capped by the Amdahl bound; a saving is never
    below 0 (a ratio under 1, a formula that over-counts, saves nothing). At L2 the ratio is
    recorded and the bound is the Amdahl bound.
  * the decision: go iff upper_bound >= the scope's optimization.go_threshold for the level. The
    point guess never decides. At L3 with no traffic signal at all (every hot ratio null) the rule
    says no-go, "no traffic signal", whatever Amdahl allows; only the person may decide otherwise.

The point guess is half the headroom, 1 + (upper - 1) / 2, with the range [1 + (upper - 1) / 4,
upper]. That is a stated prior, not a measurement; the closing milestone records the result
beside it, and the registered forecasts calibrate it over time.

Who decides. The rule decides, and the forecast says decided_by: rule. The person's own decision
is the reserved question level_go (core.loop.autonomy RESERVED, signed as core.decisions.SIGNED):
`approve --level L3 --decision go`, run by the person. register takes a verified level_go of the
level over the rule (decided_by: person). It requires one when the delegation level read is
control and the scope says optimization.attempt: by_forecast, where the decision skips a level;
under attempt: always the decision is calibration only, and the rule records it at every level.

register writes evidence/forecasts/<level>.json once, atomically, before any try of the level,
and never over an existing file. The agent commits it; registered() reads it back only when HEAD
holds the same bytes.

CLI (python3.10 -I <core>/bin/aec core.forecast ...):
  make     --profile P --level L2|L3 --formulas F.json --threshold-from-scope
           [--launch-signal TEXT ...] --cuda-original TEXT     prints the forecast
  register --level L2|L3 --file FORECAST.json                  writes it under evidence/forecasts
  show     --level L2|L3                                       prints the registered forecast
  approve  --level L2|L3 --decision go|no-go --why TEXT --decided-by NAME
                                                              the person's level_go (signed)
The threshold is read from scope.yaml only; there is no option to give one.

Exit: 0 done, 1 a forecast cannot be made or read (bad formula, no threshold, not committed),
2 refused (registered twice, registered after a try, a decision the person must make).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import sys
import tempfile
from pathlib import Path

import jsonschema
import yaml

from core import levels as L
from core.scope import SCOPE_FILE

HOT_SHARE = 0.05             # a kernel at or above this share of the wall time is hot
QUESTION = "level_go"        # the person's reserved decision (core.loop.autonomy RESERVED)
NO_SIGNAL = "no traffic signal"
MAX_EXPONENT = 64            # ** beyond this is refused: a formula is a byte count, not a puzzle


class ForecastError(ValueError):
    """A forecast cannot be made or read (exit 1)."""


class FormulaError(ForecastError):
    """A compulsory-bytes formula is not plain arithmetic over its parameters."""


class Refused(ForecastError):
    """A move the forecast rules refuse (exit 2)."""


# -- Amdahl -----------------------------------------------------------------------------------

ADDRESSABLE = {"L2": ("own_kernels", "library", "init_compile"), "L3": ("own_kernels",)}


def amdahl_bound(breakdown: dict, level: str) -> tuple[float, float]:
    """(addressable_s, bound) for `level`: bound = wall / (wall - addressable), wall the sum."""
    if level not in ADDRESSABLE:
        raise ForecastError(f"a forecast is for L2 or L3, not {level!r}")
    wall = float(sum(breakdown.values()))
    addressable = float(sum(breakdown[k] for k in ADDRESSABLE[level]))
    rest = wall - addressable
    if wall <= 0 or rest <= 0:
        raise ForecastError(f"nothing of the {wall:g} s run lies outside the {level}-addressable time: "
                            f"no finite bound; the profile's breakdown is wrong")
    return addressable, wall / rest


# -- the formula evaluator ----------------------------------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def eval_formula(text: str, params: dict[str, float]) -> float:
    """Plain arithmetic: numbers, parameter names, + - * / ** and parentheses. Anything else raises."""
    if not isinstance(text, str) or not text.strip():
        raise FormulaError("an empty formula")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"{text!r} does not parse ({e.msg})") from None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in params:
                raise FormulaError(f"{text!r}: {node.id!r} is not a stated parameter")
            v = params[node.id]
            if type(v) not in (int, float) or not math.isfinite(v):
                raise FormulaError(f"{text!r}: parameter {node.id!r} is not a finite number")
            return float(v)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > MAX_EXPONENT:
                raise FormulaError(f"{text!r}: an exponent above {MAX_EXPONENT}")
            try:
                out = _BINOPS[type(node.op)](a, b)
            except (ZeroDivisionError, OverflowError) as e:
                raise FormulaError(f"{text!r}: {e}") from None
            if isinstance(out, complex) or not math.isfinite(out):
                raise FormulaError(f"{text!r}: not a finite real number")
            return out
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        raise FormulaError(f"{text!r}: {type(node).__name__} is not allowed "
                           f"(numbers, parameter names, + - * / ** and parentheses only)")

    return ev(tree)


# -- traffic signals ----------------------------------------------------------------------------

def _hot(profile: dict) -> list[dict]:
    return [k for k in profile["kernels"] if k["own"] and k["share"] >= HOT_SHARE]


def kernel_signals(profile: dict, formulas: dict[str, tuple[str, dict]], peak_bw: float) -> list[dict]:
    """One forecast.v1 kernel entry per hot own kernel. `formulas` maps a kernel name to
    (compulsory bytes of ONE dispatch, its parameters); the run's compulsory bytes are that times
    the dispatches. A kernel with no formula or no byte counts gets ratio null and says why."""
    out = []
    for k in _hot(profile):
        text, params = formulas.get(k["name"], (None, {}))
        entry = {"name": k["name"], "compulsory_bytes_formula": text or NO_FORMULA,
                 "params": dict(params), "compulsory_bytes": None, "actual_bytes": None, "ratio": None,
                 "achieved_bw_gbs": None, "peak_bw_gbs": float(peak_bw)}
        missing = []
        if text is not None:
            per = eval_formula(text, params)
            if per <= 0:
                raise FormulaError(f"{k['name']}: {text!r} gives {per:g} compulsory bytes; a kernel moves some")
            entry["compulsory_bytes"] = per * k["dispatches"]
        else:
            missing.append("no compulsory-bytes formula stated")
        if k["bytes_read"] is not None and k["bytes_written"] is not None:
            entry["actual_bytes"] = float(k["bytes_read"] + k["bytes_written"])
            if k["time_s"] > 0:
                entry["achieved_bw_gbs"] = entry["actual_bytes"] / k["time_s"] / 1e9
        else:
            why = (k.get("missing") or {})
            missing.append("no byte counts in the profile ("
                           + "; ".join(why.get(f, f"{f} null") for f in ("bytes_read", "bytes_written")
                                       if k[f] is None) + ")")
        if entry["compulsory_bytes"] and entry["actual_bytes"] is not None:
            entry["ratio"] = entry["actual_bytes"] / entry["compulsory_bytes"]
        else:
            entry["missing"] = "; ".join(missing)
        out.append(entry)
    return out


def traffic_saving(profile: dict, signals: list[dict]) -> float:
    """Seconds the hot kernels could save at best: time * (1 - 1/ratio), never below 0."""
    time_of = {k["name"]: k["time_s"] for k in _hot(profile)}
    return sum(time_of[s["name"]] * max(0.0, 1.0 - 1.0 / s["ratio"])
               for s in signals if s["ratio"])


# -- the forecast ---------------------------------------------------------------------------

def _rule(upper: float, threshold: float) -> str:
    return "go" if upper >= threshold else "no-go"


def forecast(profile: dict, level: str, *, formulas: dict, launch_signals: list[str], cuda_original: str,
             threshold: float, target_perf: dict, based_on: dict) -> dict:
    """forecast.v1 for `level` from `profile`, without registered_at. `target_perf` is the target
    profile's perf block; its peak_bandwidth_gbs is the roofline's peak."""
    try:
        peak = float(target_perf["peak_bandwidth_gbs"]["value"])
    except (KeyError, TypeError, ValueError):
        raise ForecastError("the target profile has no perf.peak_bandwidth_gbs") from None
    if not (isinstance(threshold, (int, float)) and threshold >= 1):
        raise ForecastError(f"threshold {threshold!r} is not a number >= 1")
    addressable, bound = amdahl_bound(profile["breakdown"], level)
    signals = kernel_signals(profile, formulas, peak)
    wall = float(sum(profile["breakdown"].values()))
    if level == "L3":
        upper = min(wall / (wall - traffic_saving(profile, signals)), bound)
        if not any(s["ratio"] is not None for s in signals):
            # no ratio saves nothing: upper is 1.0, a no-go at every threshold; only level_go overrides it
            reason = (f"{NO_SIGNAL}: no hot own kernel has an actual/compulsory ratio; the Amdahl-only "
                      f"bound is {bound:.3f}, which only the person may act on (level_go)")
        else:
            reason = (f"traffic bound {upper:.3f} (Amdahl {bound:.3f}) against threshold {threshold:g}")
    else:
        upper = bound
        reason = f"Amdahl bound {bound:.3f} over own kernels, library and init/compile against {threshold:g}"
    decision = _rule(upper, threshold)
    point = 1 + (upper - 1) / 2
    doc = {"schema_version": "forecast.v1", "level": level, "based_on": dict(based_on),
           "amdahl": {"addressable_s": addressable, "bound": bound}, "kernels": signals,
           "launch_signals": list(launch_signals), "cuda_original": cuda_original,
           "upper_bound": upper, "point_guess": point, "range": [1 + (upper - 1) / 4, upper],
           "threshold": float(threshold), "decision": decision, "decided_by": "rule",
           "reason": f"{decision}: {reason}"}
    problems = check(doc)
    if problems:
        raise ForecastError("the forecast breaks its contract: " + "; ".join(problems))
    return doc


def check(doc: object) -> list[str]:
    """Every reason `doc` is not a valid forecast.v1; empty when it is."""
    errs = [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in jsonschema.Draft7Validator(L.schema("forecast.v1")).iter_errors(doc)]
    return errs or L._semantic(doc, "forecast.v1")  # noqa: SLF001 - the one semantic rule set


# -- the scope -------------------------------------------------------------------------------

def _scope(root: Path) -> dict:
    try:
        doc = yaml.safe_load((Path(root) / SCOPE_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ForecastError(f"{SCOPE_FILE} cannot be read ({type(e).__name__})") from None
    opt = doc.get("optimization") if isinstance(doc, dict) else None
    return opt if isinstance(opt, dict) else {}


def threshold_from_scope(root: Path, level: str) -> float:
    """The person's optimization.go_threshold[level]; there is no other source."""
    t = _scope(root).get("go_threshold")
    v = t.get(level) if isinstance(t, dict) else None
    if type(v) not in (int, float) or v < 1:
        raise ForecastError(f"{SCOPE_FILE} has no optimization.go_threshold.{level} (a number >= 1): "
                            f"the person answers it in onboarding")
    return float(v)


# -- the person's decision -------------------------------------------------------------------

def person_decision(root: Path, level: str) -> str | None:
    """'go' or 'no-go' from the latest verified level_go of `level`, or None."""
    from core import decisions
    from core.loop.autonomy import DECISION_LOG
    entries, _ = decisions.read_log(Path(root), DECISION_LOG)
    found = None
    for e in entries:
        if e.get("question") != QUESTION:
            continue
        parts = str(e.get("answer", "")).split()
        if len(parts) == 2 and parts[0] == level and parts[1] in ("go", "no-go") \
                and decisions.refusal(Path(root), e) is None:
            found = parts[1]
    return found


def autonomy_read(root: Path) -> dict:
    """The delegation level as a gate reads it (core.autonomy.read)."""
    from core import autonomy
    return autonomy.read(Path(root))


def _needs_person(root: Path) -> bool:
    if _scope(root).get("attempt") != "by_forecast":
        return False
    from core import autonomy
    try:
        return autonomy.gate_level(autonomy_read(root)) == "control"
    except Exception:  # noqa: BLE001 - an unreadable level is control, never the agent's
        return True


# -- register ---------------------------------------------------------------------------------

NO_FORMULA = "(none stated)"


def perf_of(target: str) -> dict:
    """The target profile's perf facts, through the target_perf provider (contracts/gates.yaml)."""
    from core import providers
    fn = providers.provider("target_perf")
    if fn is None:
        raise ForecastError("no target_perf provider in contracts/gates.yaml: a forecast needs the target's perf")
    try:
        return dict(fn(target) or {})
    except ValueError as exc:  # the target layer's own error (an unknown or broken profile)
        raise ForecastError(str(exc)) from None


def rederive(root: Path, level: str, doc: dict, *, target_perf: dict | None = None) -> dict:
    """The forecast `doc` must equal: made again from the profile it cites (checked by sha256, inside
    the project), its own formulas and inputs, and the scope's threshold. Raises Refused."""
    root = Path(root)
    try:
        ref = doc["based_on"]
        rel, want = ref["path"], ref["sha256"]
        formulas = {k["name"]: (k["compulsory_bytes_formula"], k["params"]) for k in doc["kernels"]
                    if k["compulsory_bytes_formula"] != NO_FORMULA}
        inputs = doc["launch_signals"], doc["cuda_original"]
    except (KeyError, TypeError):
        raise Refused("the forecast lacks based_on, kernels, launch_signals or cuda_original") from None
    base = root.resolve()
    path = (root / str(rel)).resolve()
    if Path(str(rel)).is_absolute() or base not in path.parents:
        raise Refused(f"based_on.path {rel!r} is not a file inside the project")
    from core import gitenv
    try:                           # the committed bytes, read once: hashed and parsed are the same
        data = gitenv.read_blob(root, "HEAD", path.relative_to(base).as_posix())
    except gitenv.ObjectError as exc:
        raise Refused(str(exc)) from None
    if data is None:
        raise Refused(f"{rel}, the profile the forecast cites, is not committed: commit it before register")
    if hashlib.sha256(data).hexdigest() != want:
        raise Refused(f"{rel} in HEAD is not the profile the forecast was made from (sha256 differs)")
    try:
        prof = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{rel} in HEAD is not JSON") from None
    bad = [e.message for e in jsonschema.Draft7Validator(L.schema("profile.v1")).iter_errors(prof)]
    bad = bad or L._semantic(prof, "profile.v1")  # noqa: SLF001
    if bad:
        raise Refused(f"{rel} in HEAD is not a valid profile.v1: " + "; ".join(bad[:3]))
    if target_perf is None:
        target_perf = perf_of(prof["target"])
    return forecast(prof, level, formulas=formulas, launch_signals=inputs[0], cuda_original=inputs[1],
                    threshold=threshold_from_scope(root, level), target_perf=target_perf, based_on=dict(ref))


def verify(root: Path, level: str, doc: dict, *, target_perf: dict | None = None) -> None:
    """Raise Refused unless `doc` is the level's forecast as register writes it: the contract holds;
    every field but decision, decided_by, reason and registered_at is what rederive() gives; a rule
    decision is the rule's and the delegation level does not reserve it to the person; a person's
    decision is their counted level_go of the level, as it stands now."""
    problems = check(doc)
    if problems:
        raise Refused("the forecast breaks its contract: " + "; ".join(problems))
    if doc.get("level") != level:
        raise Refused(f"the forecast is for {doc.get('level')!r}, not {level}")
    own = ("decision", "decided_by", "reason", "registered_at")
    expected = rederive(root, level, {k: v for k, v in doc.items() if k != "registered_at"},
                        target_perf=target_perf)
    diff = sorted(k for k in (set(doc) | set(expected)) - set(own) if doc.get(k) != expected.get(k))
    if diff:
        raise Refused(f"the forecast is not what its profile, formulas and the scope's threshold give "
                      f"(differs in: {', '.join(diff)})")
    if doc["decided_by"] == "rule":       # check() holds a rule decision to upper_bound and threshold
        if _needs_person(root):
            raise Refused(f"at delegation level control with attempt: by_forecast the person decides {level}: "
                          f"they run `aec core.forecast approve --level {level} --decision go|no-go "
                          f"--why ... --decided-by NAME`")
    elif person_decision(root, level) != doc["decision"]:
        raise Refused(f"decided_by person {doc['decision']!r} with no counted level_go {level} "
                      f"{doc['decision']} in the decision log")


def register(root: Path, level: str, doc: dict, *, at: str | None = None,
             target_perf: dict | None = None) -> Path:
    """Write `doc` as the level's forecast, once, before any try, only when rederive() gives exactly
    `doc`. `target_perf` replaces the target's own perf facts (tests). Raises Refused or ForecastError."""
    root = Path(root)
    path = L.forecast_path(root, level)
    if doc.get("level") != level:
        raise ForecastError(f"the forecast is for {doc.get('level')!r}, not {level}")
    if path.exists() or path.is_symlink():
        raise Refused(f"{path.relative_to(root)} is registered already; a forecast is never edited")
    tries = L.tries_dir(root, level)
    if tries.exists() and any(tries.iterdir()):
        raise Refused(f"{level} has tries already ({tries.relative_to(root)}): a forecast comes before them")
    if doc.get("decided_by") != "rule" or "registered_at" in doc:
        raise Refused("register takes the forecast core.forecast make printed, as printed: decided_by rule, "
                      "no registered_at; the person's decision is their level_go")
    expected = rederive(root, level, doc, target_perf=target_perf)
    if doc != expected:
        diff = sorted(k for k in set(doc) | set(expected) if doc.get(k) != expected.get(k))
        raise Refused(f"the forecast is not what its profile, formulas and the scope's threshold give "
                      f"(differs in: {', '.join(diff)}); make it again with core.forecast make")
    doc = dict(doc)
    person = person_decision(root, level)
    if person is not None:
        doc.update(decision=person, decided_by="person",
                   reason=f"{person}: the person's level_go; the rule said {doc['decision']}. {doc['reason']}")
    from datetime import datetime, timezone
    doc["registered_at"] = at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    verify(root, level, doc, target_perf=target_perf)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{level}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)          # fails if the file appeared meanwhile: never overwrites
    except FileExistsError:
        raise Refused(f"{path.relative_to(root)} appeared while registering; nothing written") from None
    finally:
        os.unlink(tmp)
    return path


def registered(root: Path, level: str, *, target_perf: dict | None = None) -> dict:
    """The level's forecast, only when HEAD holds exactly these bytes and verify() passes."""
    from core import gitenv
    root = Path(root)
    path = L.forecast_path(root, level)
    rel = path.relative_to(root).as_posix()
    try:
        data = path.read_bytes()
    except OSError:
        raise ForecastError(f"{rel} is not registered") from None
    head = gitenv.read_blob(root, "HEAD", rel)
    if head != data:
        raise ForecastError(f"{rel} is " + ("not committed" if head is None else "changed since its commit")
                            + ": a forecast counts only as committed")
    try:
        doc = L.load(path, "forecast.v1")
    except L.LevelError as exc:
        raise Refused(str(exc)) from None
    verify(root, level, doc, target_perf=target_perf)
    return doc


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -- CLI ----------------------------------------------------------------------------------------

def _load_formulas(path: Path) -> dict[str, tuple[str, dict]]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ForecastError(f"{path}: unreadable ({type(e).__name__})") from None
    if not isinstance(raw, dict):
        raise ForecastError(f"{path}: a map of kernel name to {{formula, params}}")
    out = {}
    for name, v in raw.items():
        if not (isinstance(v, dict) and isinstance(v.get("formula"), str) and isinstance(v.get("params", {}), dict)):
            raise ForecastError(f"{path}: {name!r} needs a formula string and a params map")
        out[name] = (v["formula"], v.get("params", {}))
    return out


def main(argv: list[str] | None = None) -> int:
    from core.paths import ProjectNotFoundError, project_root
    p = argparse.ArgumentParser(prog="python3.10 -I <core>/bin/aec core.forecast",
                                description="the pre-registered go/no-go forecast of a port level", allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("make", "register", "show", "approve"):
        s = sub.add_parser(name, allow_abbrev=False)   # --threshold must never pass for --threshold-from-scope
        s.add_argument("--root", type=Path, default=None)
        s.add_argument("--level", required=True, choices=("L2", "L3"))
        if name == "make":
            s.add_argument("--profile", type=Path, required=True)
            s.add_argument("--formulas", type=Path, required=True)
            s.add_argument("--threshold-from-scope", action="store_true", required=True,
                           help="required: the threshold is the scope's optimization.go_threshold")
            s.add_argument("--launch-signal", action="append", default=[])
            s.add_argument("--cuda-original", required=True)
        elif name == "register":
            s.add_argument("--file", type=Path, required=True)
        elif name == "approve":
            s.add_argument("--decision", required=True, choices=("go", "no-go"))
            s.add_argument("--why", required=True)
            s.add_argument("--decided-by", required=True, help="the person's name")
    args = p.parse_args(argv)
    try:
        root = project_root(args.root)
    except ProjectNotFoundError as exc:
        print(f"forecast: {exc}", file=sys.stderr)
        return 1
    try:
        if args.cmd == "make":
            prof = L.load(args.profile, "profile.v1")
            perf = perf_of(prof["target"])
            if not perf:
                raise ForecastError(f"target {prof['target']} has no perf facts")
            rel = Path(os.path.relpath(args.profile.resolve(), root.resolve())).as_posix()
            doc = forecast(prof, args.level, formulas=_load_formulas(args.formulas),
                           launch_signals=args.launch_signal, cuda_original=args.cuda_original,
                           threshold=threshold_from_scope(root, args.level), target_perf=perf,
                           based_on={"path": rel, "sha256": sha256_of(args.profile)})
            print(json.dumps(doc, indent=2, sort_keys=True))
        elif args.cmd == "register":
            try:
                doc = json.loads(args.file.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as e:
                raise ForecastError(f"{args.file}: unreadable ({type(e).__name__})") from None
            path = register(root, args.level, doc)
            print(f"registered {path.relative_to(root)}; commit it before the first {args.level} try")
        elif args.cmd == "show":
            print(json.dumps(registered(root, args.level), indent=2, sort_keys=True))
        else:
            from core import decisions
            from core.loop import autonomy as A
            log = root / "evidence" / A.DECISION_LOG
            try:
                A.record(QUESTION, f"{args.level} {args.decision}", args.why, args.decided_by, log_path=log)
            except (A.ReservedDecisionError, decisions.DecisionError) as exc:
                raise Refused(str(exc)) from None
            print(f"recorded the person's level_go: {args.level} {args.decision}")
    except Refused as exc:
        print(f"forecast: REFUSED: {exc}", file=sys.stderr)
        return 2
    except (ForecastError, L.LevelError) as exc:
        print(f"forecast: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
