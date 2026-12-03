"""Render standard Manim LaTeX through the parent of the single-process scene worker."""

import json
import re
import shutil
import subprocess
import time
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


PREAMBLE = r"""\documentclass[preview]{standalone}
\usepackage[english]{babel}
\usepackage{amsmath,amssymb}"""
ENVIRONMENTS = {"align*", "align", "equation*", "equation", "gather*", "gather", "center", "displaymath"}
NESTED = frozenset("aligned alignedat gathered split matrix pmatrix bmatrix Bmatrix vmatrix Vmatrix "
                   "smallmatrix cases array".split())
MANIM_GROUP = re.compile(r"\\special\{dvisvgm:raw (?:<g id='unique\d{3,6}(?:substring)?'>|</g>)\}")
COMMANDS = frozenset("""
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho
    varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi
    Psi Omega frac dfrac tfrac binom dbinom tbinom sqrt sum prod coprod int iint iiint oint lim limsup liminf
    sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln exp min max sup inf det dim ker gcd
    Pr mod bmod pmod overline underline widehat widetilde hat bar vec dot ddot tilde check breve acute grave
    circ bullet cdot cdots ldots vdots ddots dots times div ast star pm mp le leq ge geq ne neq approx sim simeq
    equiv cong propto in ni notin subset subseteq supset supseteq cup cap setminus forall exists nexists emptyset
    varnothing partial nabla infinity infty angle measuredangle perp parallel mid vert Vert lvert rvert lVert rVert
    to gets mapsto rightarrow leftarrow leftrightarrow Rightarrow Leftarrow Leftrightarrow longrightarrow
    longleftarrow Longrightarrow longmapsto uparrow downarrow iff implies therefore because top bot prime
    left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr langle rangle lceil rceil
    lfloor rfloor text textbf textit textnormal textrm mathbb mathbf mathrm mathit mathcal mathsf mathtt mathfrak
    mathscr mathnormal boldsymbol operatorname limits nolimits displaystyle textstyle scriptstyle scriptscriptstyle
    quad qquad thinspace medspace thickspace enspace phantom vphantom hphantom underbrace overbrace overset
    underset stackrel cancel boxed dfrac lbrace rbrace slash hbar ell Re Im wp imath jmath aleph neg land lor
    oplus otimes odot plus minus degree complement dagger ddagger colon strut
""".split())
SYMBOLS = frozenset(r"\{}%,;:!|_&#$^~ ")
TOKEN = re.compile(r"\\([A-Za-z]+|[^\n])")
ENV_NAME = re.compile(r"[ \t\r\n]*\{([A-Za-z*]+)\}")
REQUEST_LIMIT = 192


def _publish(path, content):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(content), encoding="utf-8")
    deadline = time.monotonic() + 1
    while True:
        try:
            staged.replace(path)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.025)


def fraction_latex(value):
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    sign = "-" if value < 0 else ""
    return rf"{sign}\frac{{{abs(value.numerator)}}}{{{value.denominator}}}"


def monomial_latex(coefficient, degree):
    if not coefficient or not degree:
        return fraction_latex(coefficient)
    leading = "" if coefficient == 1 else "-" if coefficient == -1 else fraction_latex(coefficient)
    exponent = "" if degree == 1 else rf"^{{{degree}}}"
    return f"{leading}x{exponent}"


def validate_formula(expression, environment, *, manim_groups=False):
    if environment is not None and (not isinstance(environment, str) or environment not in ENVIRONMENTS):
        raise ValueError("Use a standard Manim LaTeX environment such as align* or center.")
    if not isinstance(expression, str) or not 0 < len(expression) <= 4096:
        raise ValueError("Use a LaTeX expression of at most 4,096 characters.")
    plain = MANIM_GROUP.sub("", expression) if manim_groups else expression
    if not plain.isascii() or "^^" in plain or any(ord(ch) < 32 and ch not in "\t\n\r" for ch in plain):
        raise ValueError("Use LaTeX commands for math symbols, such as \\times or \\pi.")
    for match in TOKEN.finditer(plain):
        command = match[1]
        if command in {"begin", "end"}:
            name = ENV_NAME.match(plain, match.end())
            if name is None:
                raise ValueError(f"Expected a LaTeX environment name after \\{command}.")
            if name[1] not in NESTED:
                raise ValueError(f"Unsupported LaTeX environment {name[1]} in the Studio renderer.")
            continue
        if command not in COMMANDS and not (len(command) == 1 and command in SYMBOLS):
            raise ValueError(f"Unsupported LaTeX command \\{command} in the Studio renderer.")
    if "%" in TOKEN.sub("", plain):
        raise ValueError("Escape percent as \\% in LaTeX equations.")


def _compile(expression, environment, directory, latex, dvisvgm, timeout):
    begin = rf"\begin{{{environment}}}" if environment else ""
    end = rf"\end{{{environment}}}" if environment else ""
    document = "\n".join((PREAMBLE, r"\begin{document}", begin, expression, end, r"\end{document}"))
    with TemporaryDirectory(dir=directory) as folder:
        work = Path(folder)
        (work / "formula.tex").write_text(document, encoding="utf-8")
        commands = [[latex, "-disable-installer", "-disable-write18", "-interaction=nonstopmode",
                     "-halt-on-error", "formula.tex"],
                    [dvisvgm, "--no-fonts", "--exact-bbox", "--output=formula.svg", "formula.dvi"]]
        deadline = time.monotonic() + timeout
        for command in commands:
            result = subprocess.run(command, cwd=work, timeout=max(0.1, deadline - time.monotonic()),
                                    capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode:
                logs = result.stdout.decode("utf-8", "replace") + "\n" + result.stderr.decode("utf-8", "replace")
                relevant = [line.strip() for line in logs.splitlines() if line.startswith(("!", "l.", "ERROR:"))]
                raise ValueError("LaTeX could not render the equation. " + (" ".join(relevant) or logs.strip()[-350:])[:450])
        svg = work / "formula.svg"
        if not svg.is_file():
            raise ValueError("LaTeX produced no visible equation.")
        return svg.read_bytes()


class LatexBroker:
    """Serve only expression data. Scene code never chooses a binary, template or path."""

    def __init__(self, directory, cache):
        self.directory = directory
        self.cache = cache
        self.latex = shutil.which("latex")
        self.dvisvgm = shutil.which("dvisvgm")
        self.requests = 0
        self.compiled = 0
        self.cached = 0
        self.service_seconds = 0.0
        self.compile_seconds = 0.0
        self.toolchain = None

    def serve_one(self, timeout):
        slot = self.requests + 1
        request = self.directory / f"tex-request-{slot:03}.json"
        try:
            with request.open("rb") as stream:
                content = stream.read(32768)
        except (FileNotFoundError, PermissionError):
            return
        self.requests = slot
        started = time.perf_counter()
        response = {}
        try:
            payload = json.loads(content)
            if self.requests > REQUEST_LIMIT:
                raise ValueError("This render exceeded the LaTeX equation budget. Split it into smaller scenes.")
            expression, environment = payload["expression"], payload["environment"]
            validate_formula(expression, environment, manim_groups=True)
            if not self.latex or not self.dvisvgm:
                raise ValueError("Install MiKTeX with latex and dvisvgm on PATH, then restart Studio.")
            if self.toolchain is None:
                self.toolchain = [(path, Path(path).stat().st_mtime_ns) for path in (self.latex, self.dvisvgm)]
            token = sha256(json.dumps([PREAMBLE, self.toolchain, expression, environment]).encode()).hexdigest()
            self.cache.mkdir(parents=True, exist_ok=True)
            cached = self.cache / (token + ".svg")
            if cached.is_file():
                self.cached += 1
            else:
                compile_started = time.perf_counter()
                try:
                    data = _compile(expression, environment, self.directory, self.latex, self.dvisvgm, min(timeout, 15))
                finally:
                    self.compile_seconds += time.perf_counter() - compile_started
                with TemporaryDirectory(dir=self.cache) as folder:
                    staged = Path(folder) / "formula.svg"
                    staged.write_bytes(data)
                    staged.replace(cached)
                self.compiled += 1
            target = self.directory / cached.name
            if not target.is_file():
                shutil.copyfile(cached, target)
            response["svg"] = target.name
        except subprocess.TimeoutExpired:
            response["error"] = "LaTeX timed out. Check that MiKTeX has the required packages installed."
        except (OSError, ValueError, KeyError, TypeError) as exc:
            response["error"] = str(exc)
        _publish(self.directory / f"tex-response-{slot:03}.json", response)
        self.service_seconds += time.perf_counter() - started


def install_worker_latex(directory):
    from manim.mobject.text import tex_mobject
    from manim.utils import tex_file_writing
    from manim.utils.tex import TexTemplate

    assets = {}
    sequence = 0
    default_template = TexTemplate()

    def tex_to_svg(expression, environment=None, tex_template=None):
        nonlocal sequence
        if tex_template is not None and tex_template != default_template:
            raise ValueError("Studio LaTeX uses Manim's default template. Remove custom TeX templates.")
        key = (expression, environment)
        if key in assets:
            return assets[key]
        sequence += 1
        if sequence > REQUEST_LIMIT:
            raise ValueError("This render exceeded the LaTeX equation budget. Split it into smaller scenes.")
        request = directory / f"tex-request-{sequence:03}.json"
        _publish(request, {"expression": expression, "environment": environment})
        response = directory / f"tex-response-{sequence:03}.json"
        deadline = time.monotonic() + 20
        while True:
            try:
                result = json.loads(response.read_bytes())
                break
            except (FileNotFoundError, PermissionError):
                if time.monotonic() >= deadline:
                    raise ValueError("The Studio LaTeX service timed out.") from None
                time.sleep(0.025)
        if "error" in result:
            raise ValueError(result["error"])
        assets[key] = directory / result["svg"]
        return assets[key]

    tex_mobject.tex_to_svg_file = tex_file_writing.tex_to_svg_file = tex_to_svg
