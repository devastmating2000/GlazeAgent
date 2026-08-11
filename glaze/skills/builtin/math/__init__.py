"""Arithmetic, units and statistics — computed, not guessed.

Language models are unreliable at arithmetic and confidently wrong about unit
conversions. These tools are exact.

The expression evaluator walks a parsed AST and permits only literals,
arithmetic, comparisons and a whitelist of maths functions. It never calls
``eval``: attribute access, imports, calls to anything unlisted, and every other
route to executing code are rejected before evaluation starts.
"""

from __future__ import annotations

import ast
import math
import operator
import random
import statistics
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: The only operators the evaluator will execute.
_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_COMPARE_OPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
    ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}

#: The only names an expression may reference.
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len,
    "int": int, "float": float, "pow": pow,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log2": math.log2,
    "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "ceil": math.ceil, "floor": math.floor, "trunc": math.trunc,
    "factorial": math.factorial, "gcd": math.gcd, "hypot": math.hypot,
    "degrees": math.degrees, "radians": math.radians, "fabs": math.fabs,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}

#: Conversion factors to a base unit per dimension.
UNITS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "nmi": 1852.0,
    },
    "mass": {
        "mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,
        "oz": 0.028349523125, "lb": 0.45359237, "st": 6.35029318,
    },
    "volume": {
        "ml": 0.001, "l": 1.0, "m3": 1000.0,
        "tsp": 0.00492892, "tbsp": 0.0147868, "cup": 0.24,
        "pt": 0.473176, "qt": 0.946353, "gal": 3.785412,
    },
    "time": {
        "ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0,
        "day": 86400.0, "week": 604800.0, "year": 31557600.0,
    },
    "data": {
        "b": 1.0, "kb": 1024.0, "mb": 1024.0**2, "gb": 1024.0**3, "tb": 1024.0**4,
        "bit": 0.125,
    },
    "speed": {"m/s": 1.0, "km/h": 0.277778, "mph": 0.44704, "knot": 0.514444},
    "area": {"m2": 1.0, "km2": 1e6, "cm2": 1e-4, "ha": 1e4, "acre": 4046.856, "ft2": 0.092903},
}


def safe_eval(expression: str) -> Any:
    """Evaluate an arithmetic expression without executing arbitrary code."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(f"could not parse {expression!r}: {exc.msg}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, complex, bool)):
                return node.value
            raise ToolExecutionError(f"literal {node.value!r} is not a number")
        if isinstance(node, ast.BinOp):
            handler = _BINARY_OPS.get(type(node.op))
            if handler is None:
                raise ToolExecutionError(f"operator {type(node.op).__name__} is not allowed")
            left, right = _eval(node.left), _eval(node.right)
            # Guard the two ways arithmetic can hang or exhaust memory.
            if isinstance(node.op, ast.Pow) and abs(_as_number(right)) > 1000:
                raise ToolExecutionError("exponent too large")
            try:
                return handler(left, right)
            except ZeroDivisionError as exc:
                raise ToolExecutionError("division by zero") from exc
        if isinstance(node, ast.UnaryOp):
            handler = _UNARY_OPS.get(type(node.op))
            if handler is None:
                raise ToolExecutionError("unary operator is not allowed")
            return handler(_eval(node.operand))
        if isinstance(node, ast.Compare):
            result = _eval(node.left)
            for op, comparator in zip(node.ops, node.comparators, strict=False):
                handler = _COMPARE_OPS.get(type(op))
                if handler is None:
                    raise ToolExecutionError("comparison is not allowed")
                right = _eval(comparator)
                if not handler(result, right):
                    return False
                result = right
            return True
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                # Blocks `().__class__...`, `os.system(...)` and every other
                # attribute-based route out of the sandbox.
                raise ToolExecutionError("attribute access is not allowed in an expression")
            if node.func.id not in _FUNCTIONS:
                raise ToolExecutionError(
                    f"function {node.func.id!r} is not allowed. Available: "
                    f"{', '.join(sorted(_FUNCTIONS))}"
                )
            if node.keywords:
                raise ToolExecutionError("keyword arguments are not supported")
            return _FUNCTIONS[node.func.id](*[_eval(a) for a in node.args])
        if isinstance(node, ast.Name):
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise ToolExecutionError(
                f"unknown name {node.id!r}. Known constants: {', '.join(_CONSTANTS)}"
            )
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(element) for element in node.elts]
        raise ToolExecutionError(f"{type(node).__name__} is not allowed in an expression")

    return _eval(tree)


def _as_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolExecutionError(f"expected a number, got {type(value).__name__}")
    return float(value)


class CalculateTool(Tool):
    name = "calculate"
    description = (
        "Evaluate an arithmetic expression exactly. Supports + - * / // % **, "
        "comparisons, and functions like sqrt, log, sin, factorial. Use this "
        "rather than doing arithmetic in your head."
    )
    risk = RiskLevel.SAFE
    tags = ("math", "utility")
    examples = ("what's 17% of 2340?", "calculate sqrt(2) * 100")

    class Args(ToolArgs):
        expression: str = Field(description="e.g. '(1 + 2) * 3', 'sqrt(16)', '2 ** 10'")
        precision: int = Field(default=10, ge=0, le=15, description="Decimal places to round to.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        value = safe_eval(args.expression)
        if isinstance(value, float):
            rounded = round(value, args.precision)
            value = int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded
        return {
            "expression": args.expression,
            "result": value,
            "summary": f"{args.expression} = {value}",
        }


class ConvertUnitsTool(Tool):
    name = "convert"
    description = (
        "Convert between units of length, mass, volume, time, data, speed, area "
        "or temperature."
    )
    risk = RiskLevel.SAFE
    tags = ("math", "utility")
    examples = ("how many km in 5 miles?", "convert 180 F to celsius")

    class Args(ToolArgs):
        value: float
        from_unit: str = Field(description="e.g. 'mi', 'kg', 'gb', 'celsius'")
        to_unit: str = Field(description="e.g. 'km', 'lb', 'mb', 'fahrenheit'")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        source = args.from_unit.strip().lower()
        target = args.to_unit.strip().lower()

        temperature = {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}
        if source in temperature or target in temperature:
            result = _convert_temperature(args.value, source, target)
        else:
            dimension = next(
                (name for name, units in UNITS.items() if source in units and target in units),
                None,
            )
            if dimension is None:
                known = {name: sorted(units) for name, units in UNITS.items()}
                raise ToolExecutionError(
                    f"cannot convert {source!r} to {target!r} — they are not the same kind of "
                    f"quantity, or the unit is unknown. Known units: {known}"
                )
            result = args.value * UNITS[dimension][source] / UNITS[dimension][target]

        rounded = round(result, 6)
        rendered = int(rounded) if float(rounded).is_integer() else rounded
        return {
            "value": args.value,
            "from": args.from_unit,
            "to": args.to_unit,
            "result": rendered,
            "summary": f"{args.value} {args.from_unit} = {rendered} {args.to_unit}",
        }


class StatisticsTool(Tool):
    name = "statistics"
    description = (
        "Summary statistics for a list of numbers: mean, median, mode, standard "
        "deviation, quartiles, range and sum."
    )
    risk = RiskLevel.SAFE
    tags = ("math", "data")
    examples = ("what's the average of these numbers?",)

    class Args(ToolArgs):
        values: list[float] = Field(min_length=1, description="The numbers to summarise.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        values = sorted(args.values)
        count = len(values)
        result: dict[str, Any] = {
            "count": count,
            "sum": round(sum(values), 10),
            "mean": round(statistics.fmean(values), 10),
            "median": round(statistics.median(values), 10),
            "min": values[0],
            "max": values[-1],
            "range": round(values[-1] - values[0], 10),
        }
        if count > 1:
            result["stdev"] = round(statistics.stdev(values), 10)
            result["variance"] = round(statistics.variance(values), 10)
            quartiles = statistics.quantiles(values, n=4)
            result["q1"], result["q3"] = round(quartiles[0], 10), round(quartiles[2], 10)
        try:
            result["mode"] = statistics.mode(values)
        except statistics.StatisticsError:
            result["mode"] = None
        result["summary"] = (
            f"n={count}  mean={result['mean']:g}  median={result['median']:g}  "
            f"min={result['min']:g}  max={result['max']:g}"
            + (f"  sd={result['stdev']:g}" if count > 1 else "")
        )
        return result


class PercentageTool(Tool):
    name = "percentage"
    description = (
        "Percentage arithmetic: X% of Y, what percent X is of Y, and percentage "
        "change between two values."
    )
    risk = RiskLevel.SAFE
    tags = ("math",)
    examples = ("what's 15% of 80?", "what percentage increase is 120 from 100?")

    class Args(ToolArgs):
        operation: Literal["of", "is_what_percent_of", "change", "increase", "decrease"]
        value: float
        reference: float

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        value, reference = args.value, args.reference
        if args.operation in ("is_what_percent_of", "change") and reference == 0:
            raise ToolExecutionError("the reference value cannot be zero")

        result, summary = {
            "of": (
                value / 100 * reference,
                f"{value}% of {reference} = {value / 100 * reference:g}",
            ),
            "is_what_percent_of": (
                value / reference * 100,
                f"{value} is {value / reference * 100:g}% of {reference}",
            ),
            "change": (
                (reference - value) / abs(value) * 100 if value else 0.0,
                f"{value} → {reference} is a "
                f"{((reference - value) / abs(value) * 100 if value else 0):+.2f}% change",
            ),
            "increase": (
                value * (1 + reference / 100),
                f"{value} increased by {reference}% = {value * (1 + reference / 100):g}",
            ),
            "decrease": (
                value * (1 - reference / 100),
                f"{value} decreased by {reference}% = {value * (1 - reference / 100):g}",
            ),
        }[args.operation]
        return {"operation": args.operation, "result": round(result, 10), "summary": summary}


class BaseConvertTool(Tool):
    name = "base_convert"
    description = "Convert a number between binary, octal, decimal and hexadecimal."
    risk = RiskLevel.SAFE
    tags = ("math", "development")

    class Args(ToolArgs):
        value: str = Field(description="The number, as text (e.g. 'ff', '1010').")
        from_base: int = Field(default=10, ge=2, le=36)
        to_base: int = Field(default=16, ge=2, le=36)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        cleaned = args.value.strip().lower().removeprefix("0x").removeprefix("0b").removeprefix("0o")
        try:
            number = int(cleaned, args.from_base)
        except ValueError as exc:
            raise ToolExecutionError(
                f"{args.value!r} is not a valid base-{args.from_base} number"
            ) from exc

        digits = "0123456789abcdefghijklmnopqrstuvwxyz"
        if number == 0:
            rendered = "0"
        else:
            rendered, remainder = "", abs(number)
            while remainder:
                rendered = digits[remainder % args.to_base] + rendered
                remainder //= args.to_base
            if number < 0:
                rendered = "-" + rendered

        return {
            "input": args.value,
            "decimal": number,
            "result": rendered,
            "binary": bin(number),
            "hex": hex(number),
            "octal": oct(number),
            "summary": f"{args.value} (base {args.from_base}) = {rendered} (base {args.to_base})",
        }


class RandomTool(Tool):
    name = "random"
    description = "Random numbers, a choice from a list, or a shuffle."
    risk = RiskLevel.SAFE
    tags = ("math", "utility")
    examples = ("pick one of these at random", "roll a dice")

    class Args(ToolArgs):
        operation: Literal["integer", "float", "choice", "shuffle", "sample"] = "integer"
        minimum: int = 1
        maximum: int = 100
        count: int = Field(default=1, ge=1, le=1000)
        options: list[str] = Field(default_factory=list, description="For choice/shuffle/sample.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.operation in ("choice", "shuffle", "sample") and not args.options:
            raise ToolExecutionError(f"operation={args.operation!r} needs `options`")
        if args.minimum > args.maximum:
            raise ToolExecutionError("minimum must not exceed maximum")

        if args.operation == "integer":
            values = [random.randint(args.minimum, args.maximum) for _ in range(args.count)]
        elif args.operation == "float":
            values = [round(random.uniform(args.minimum, args.maximum), 6) for _ in range(args.count)]
        elif args.operation == "choice":
            values = [random.choice(args.options) for _ in range(args.count)]
        elif args.operation == "sample":
            values = random.sample(args.options, min(args.count, len(args.options)))
        else:
            values = args.options[:]
            random.shuffle(values)

        return {
            "operation": args.operation,
            "values": values,
            "summary": ", ".join(str(v) for v in values[:50]),
        }


class MathSkill(Skill):
    """Exact arithmetic, units and statistics."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="math",
            description="Safe expression evaluation, unit conversion, statistics, "
            "percentages, base conversion and randomness.",
            version="1.0.0",
            permissions=frozenset(),
            examples=(
                "what's 17% of 2340?",
                "how many kilometres is 5 miles?",
                "what's the average of these numbers?",
            ),
            tags=("math", "utility"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            CalculateTool(),
            ConvertUnitsTool(),
            StatisticsTool(),
            PercentageTool(),
            BaseConvertTool(),
            RandomTool(),
        ]


def _convert_temperature(value: float, source: str, target: str) -> float:
    to_celsius = {
        "c": lambda v: v, "celsius": lambda v: v,
        "f": lambda v: (v - 32) * 5 / 9, "fahrenheit": lambda v: (v - 32) * 5 / 9,
        "k": lambda v: v - 273.15, "kelvin": lambda v: v - 273.15,
    }
    from_celsius = {
        "c": lambda v: v, "celsius": lambda v: v,
        "f": lambda v: v * 9 / 5 + 32, "fahrenheit": lambda v: v * 9 / 5 + 32,
        "k": lambda v: v + 273.15, "kelvin": lambda v: v + 273.15,
    }
    if source not in to_celsius or target not in from_celsius:
        raise ToolExecutionError(
            f"unknown temperature unit; use celsius, fahrenheit or kelvin (got {source}, {target})"
        )
    return from_celsius[target](to_celsius[source](value))


SKILL = MathSkill()

__all__ = ["SKILL", "MathSkill", "safe_eval"]
