import ast
import operator

from manimgpt.config import ManimGPTError
from manimgpt.dataset.schema import MATH_ARGUMENTS

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _expression(text, sympy, x):
    if len(text) > 160:
        raise ManimGPTError("Mathematical expression exceeds 160 characters")
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 40:
        raise ManimGPTError("Mathematical expression exceeds the node budget")

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10_000:
            return sympy.Integer(node.value)
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = convert(node.operand)
            return -term if isinstance(node.op, ast.USub) else term
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Pow) and right.is_Integer and 0 <= right <= 8:
                result = left**right
            elif type(node.op) in OPERATORS and (not isinstance(node.op, ast.Div) or right.is_Rational and right != 0):
                result = OPERATORS[type(node.op)](left, right)
            else:
                raise ManimGPTError("Expected polynomial arithmetic with nonzero rational divisors and powers 0–8")
            if sympy.degree(result, x) > 8 or any(abs(value.p).bit_length() > 128 or value.q.bit_length() > 128
                                                  for value in sympy.Poly(result, x).all_coeffs()):
                raise ManimGPTError("Mathematical expression exceeds the degree or coefficient budget")
            return result
        raise ManimGPTError("Only integer constants, x and polynomial operators are supported")

    return convert(tree.body)


def verify_math(claim: dict | None) -> dict:
    if claim is None:
        return {"status": "not_applicable"}
    op = claim["operation"]
    if MATH_ARGUMENTS.get(op) != len(claim["arguments"]):
        raise ManimGPTError("Unknown mathematical check or incorrect argument count")
    try:
        import sympy
    except ImportError as exc:
        raise ManimGPTError("Install the dataset extra for SymPy verification") from exc
    x = sympy.Symbol("x")
    actual = _expression(claim["expression"], sympy, x)
    expected = _expression(claim["expected"], sympy, x)
    args = [_expression(arg, sympy, x) for arg in claim["arguments"]]
    if any(not arg.is_Rational for arg in args):
        raise ManimGPTError("Math-check arguments must be exact rational numbers")
    if op in {"derivative", "derivative-at"}:
        actual = sympy.diff(actual, x)
    if op in {"derivative-at", "substitute", "equation"}:
        actual = actual.subs(x, args[0])
    if op == "equation":
        expected = expected.subs(x, args[0])
    elif op == "integral":
        actual = sympy.integrate(actual, (x, *args))
    passed = sympy.expand(actual - expected) == 0
    return {"status": "passed" if passed else "failed", "actual": str(actual), "expected": str(expected),
            "scope": "declared construction claim"}
