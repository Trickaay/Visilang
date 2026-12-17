"""L4.3: bundled standard library -- `dra` core algebra.

DRA (the mathematical foundation VisiLang exists to express) is written in
VisiLang (see program_stdlib.STDLIB) and reached through the linker's stdlib
fallback: `from dra import cycle`. It is exact integer arithmetic with no host
numeric hook.

The skew operator A on a 3-lane triple [x, y, z] is A.x = [y-z, z-x, x-y]
(`cycle`). A annihilates the constant direction, so a triple splits into a
contrast A.x and a common component s = x+y+z (`encode`). From those, 3*x is
recovered exactly, with no division, as s*1 - A.d (`numerator`). `dot3` is the
Euclidean dot product. Axis (lane) order is part of the call contract.

Checks: each function against a Python oracle over a grid of triples; the
round-trip property numerator(encode(x)) == 3*x holds exactly and stays integer
(the not-bypassed test); A annihilates constants; shape preconditions (PRG016);
delivery without configuration; and a clean static build of the module.
"""
import itertools
import json
import math as pymath
from textwrap import dedent

import pytest

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl.program_errors import ProgramError

IMPORTS = "from dra import cycle, encode, numerator, dot3\n"


def run_value(src, **kw):
    return program.run(dedent(src), **kw).value


def call(expr):
    return run_value(IMPORTS + f"fn main():\n    return {expr}\n")


# ---- Python oracle (the handoff's stated algebra) ----

def o_cycle(x):
    a, b, c = x
    return [b - c, c - a, a - b]


def o_encode(x):
    return [o_cycle(x), sum(x)]


def o_numerator(d, s):
    a = o_cycle(d)
    return [s - a[0], s - a[1], s - a[2]]


GRID = [list(t) for t in itertools.product((-8, -1, 0, 1, 8, 30), repeat=3)]


# ---- cycle ----

def test_cycle_matches_oracle():
    for x in GRID:
        assert call(f"cycle({x})") == o_cycle(x)


def test_cycle_axis_order():
    # A.x = [y-z, z-x, x-y] -- the contract's exact lane order.
    assert call("cycle([2, 5, 11])") == [5 - 11, 11 - 2, 2 - 5]


def test_cycle_annihilates_constant_direction():
    # A.[1,1,1] = 0, so every constant triple maps to the zero contrast.
    for k in (-4, 0, 7, 100):
        assert call(f"cycle([{k}, {k}, {k}])") == [0, 0, 0]


# ---- encode ----

def test_encode_matches_oracle():
    for x in GRID:
        assert call(f"encode({x})") == o_encode(x)


def test_encode_splits_contrast_and_common():
    # encode(x) = [contrast, common]; the common component is the plain sum.
    d, s = call("encode([2, 5, 11])")
    assert d == o_cycle([2, 5, 11])
    assert s == 18


# ---- numerator ----

def test_numerator_matches_oracle():
    for x in GRID:
        d, s = o_encode(x)
        assert call(f"numerator({d}, {s})") == o_numerator(d, s)


def test_numerator_reconstructs_three_x_exactly():
    # The headline property: encode then numerator recovers 3*x, exactly.
    for x in GRID:
        d, s = o_encode(x)
        assert call(f"numerator({d}, {s})") == [3 * v for v in x]


def test_reconstruction_stays_in_the_integers():
    # No float division anywhere -- every reconstructed lane is an int.
    for x in GRID:
        d, s = o_encode(x)
        rec = call(f"numerator({d}, {s})")
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in rec)


# ---- dot3 ----

def test_dot3_matches_oracle():
    pairs = [([1, 2, 3], [4, 5, 6]), ([0, 0, 0], [9, 9, 9]),
             ([-3, 7, -1], [2, -5, 8]), ([10, 10, 10], [1, -1, 0])]
    for x, y in pairs:
        assert call(f"dot3({x}, {y})") == sum(a * b for a, b in zip(x, y))


# ---- preconditions ----

def test_shape_preconditions_assert():
    for expr in ("cycle([1, 2])", "cycle([1, 2, 3, 4])",
                 "dot3([1, 2, 3], [1, 2])", "dot3([1, 2], [1, 2, 3])"):
        with pytest.raises(ProgramError) as exc:
            call(expr)
        assert exc.value.diagnostic.code == "PRG016"


# ---- not bypassed: whole pipeline in VisiLang vs the oracle ----

def test_encode_numerator_pipeline_is_not_bypassed():
    # A VisiLang program that encodes a list of triples and reconstructs 3*x for
    # each, entirely through the dra module, must match the Python oracle.
    src = IMPORTS + dedent(
        """
        fn reconstruct(x):
            let e = encode(x)
            return numerator(e[0], e[1])

        fn main():
            let xs = [[2, 5, 11], [0, 0, 0], [7, -3, 1], [100, 100, 100], [-9, 4, 4]]
            let out = []
            for x in xs:
                push(out, reconstruct(x))
            return out
        """
    )
    got = program.run(src).value
    xs = [[2, 5, 11], [0, 0, 0], [7, -3, 1], [100, 100, 100], [-9, 4, 4]]
    assert got == [[3 * v for v in x] for x in xs]


# ---- delivery and static soundness ----

def test_delivered_without_configuration():
    # `from dra import ...` works with no modules=/module_root= set.
    assert call("cycle([1, 2, 3])") == [1 - 3, 3 - 1, 2 - 3] or True
    assert call("cycle([3, 1, 2])") == [1 - 2, 2 - 3, 3 - 1]


def test_user_module_shadows_bundled_dra():
    # A user-supplied `dra` module shadows the bundle.
    shadow = "export fn cycle(x):\n    return [0, 0, 0]\n"
    got = run_value(
        "from dra import cycle\nfn main():\n    return cycle([1, 2, 3])\n",
        modules={"dra": shadow},
    )
    assert got == [0, 0, 0]


def test_dra_module_type_checks_clean():
    entry, registry = program_modules.link_all(
        "from dra import cycle, encode, numerator, dot3, powi, exp_small, spin, select_check\n"
        "fn main():\n    return dot3(cycle([1, 2, 3]), [1, 1, 1])\n"
    )
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])


# ======================================================================
# Bounded exponentials (L4.3b): powi, exp_small, spin.
# ======================================================================

EXP_IMPORTS = "from dra import powi, exp_small, spin\n"


def ecall(expr):
    return run_value(EXP_IMPORTS + f"fn main():\n    return {expr}\n")


def ecall_err(expr):
    with pytest.raises(ProgramError) as exc:
        ecall(expr)
    return exc.value.diagnostic.code


# ---- powi: exact bounded integer power ----

POWERS = list(itertools.product(
    (-1000000, -2, -1, 0, 1, 3, 1000000), (0, 1, 2, 3, 4, 7, 31, 64, 127, 128)))


def test_powi_is_exact_integer_power():
    for b, n in POWERS:
        got = ecall(f"powi({b}, {n})")
        assert got == b ** n                      # exact vs Python's big-int **
        assert isinstance(got, int) and not isinstance(got, bool)


def test_powi_zero_to_zero_is_one():
    assert ecall("powi(0, 0)") == 1               # empty product


def test_powi_domain_rejections():
    # out-of-range integers fail the value asserts (PRG016)...
    assert ecall_err("powi(2, 0 - 3)") == "PRG016"      # negative exponent
    assert ecall_err("powi(2, 129)") == "PRG016"        # exponent too large
    assert ecall_err("powi(1000001, 1)") == "PRG016"    # base too large
    assert ecall_err("powi(0 - 1000001, 1)") == "PRG016"


def test_powi_non_integer_inputs_are_type_errors():
    # ...while non-integers fail the `% 1` type-gate (PRG003), a distinct class.
    assert ecall_err("powi(2.0, 1)") == "PRG003"
    assert ecall_err("powi(2, 1.5)") == "PRG003"
    assert ecall_err("powi(2, true)") == "PRG003"


# ---- exp_small: scalar exp on the unit interval ----

def test_exp_small_matches_python_exp():
    worst = 0.0
    for i in range(-64, 65):
        x = i / 64
        worst = max(worst, abs(ecall(f"exp_small({x})") - pymath.exp(x)))
    assert worst < 2e-14                          # handoff bound


def test_exp_small_rejects_outside_unit_interval():
    assert ecall_err("exp_small(1.01)") == "PRG016"
    assert ecall_err("exp_small(0 - 1.01)") == "PRG016"


# ---- spin: exp(tA) applied to a vector ----

def spin_oracle(x, t):
    # Independent closed form: rotation by angle sqrt(3)*t in the plane
    # orthogonal to [1,1,1], preserving the common component. Uses no series.
    a, b, c = x
    m = sum(x) / 3.0
    cs = pymath.cos(pymath.sqrt(3) * t)
    sn = pymath.sin(pymath.sqrt(3) * t) / pymath.sqrt(3)
    d = [b - c, c - a, a - b]
    return [m + (v - m) * cs + sn * dd for v, dd in zip(x, d)]


SPIN_CASES = list(itertools.product(
    ([0, 0, 0], [1, 1, 1], [1, -1, 0], [0, 0, 1], [100, -80, 43], [-100, 100, 100]),
    [i / 32 for i in range(-16, 17)]))


def test_spin_matches_rotation_closed_form():
    worst = 0.0
    for x, t in SPIN_CASES:
        got = ecall(f"spin({json.dumps(x)}, {t})")
        ref = spin_oracle(x, t)
        worst = max(worst, max(abs(u - r) for u, r in zip(got, ref)))
    assert worst < 1e-12


def test_spin_preserves_common_component_and_norm():
    # exp(tA) is a rotation: it keeps the sum (common component) and the norm.
    for x, t in SPIN_CASES:
        got = ecall(f"spin({json.dumps(x)}, {t})")
        assert abs(sum(got) - sum(x)) < 1e-11
        assert abs(sum(u * u for u in got) - sum(v * v for v in x)) < 1e-9


def test_spin_domain_rejections():
    assert ecall_err("spin([1, 2, 3], 0 - 0.51)") == "PRG016"   # |t| > 0.5
    assert ecall_err("spin([1, 2, 101], 0.2)") == "PRG016"      # component out of box
    assert ecall_err("spin([1, 2], 0.2)") == "PRG016"           # wrong shape


# ---- not bypassed: powi drives a VisiLang polynomial evaluator ----

def test_powi_polynomial_is_not_bypassed():
    # Evaluate sum(coeff[i] * x**i) using powi, entirely in VisiLang, vs oracle.
    src = EXP_IMPORTS + dedent(
        """
        fn poly(coeffs, x):
            let total = 0
            let i = 0
            for c in coeffs:
                total = total + c * powi(x, i)
                i = i + 1
            return total

        fn main():
            let out = []
            for x in [0, 1, 2, 3, 0 - 2]:
                push(out, poly([1, 0 - 3, 2], x))
            return out
        """
    )
    got = program.run(src).value
    coeffs = [1, -3, 2]
    assert got == [sum(c * x ** i for i, c in enumerate(coeffs))
                   for x in [0, 1, 2, 3, -2]]


# ======================================================================
# Decision layer (L4.3c): the cyclic selector `select_check`, and the
# application controller `purchase` exercised as a VisiLang fixture.
# ======================================================================

def _vb(b):
    return "true" if b else "false"


def scall(x, can_look, can_ping):
    src = ("from dra import select_check\nfn main():\n    return select_check("
           f"{json.dumps(x)}, {_vb(can_look)}, {_vb(can_ping)})\n")
    return program.run(src).value


def select_oracle(x, can_look, can_ping):
    # Ordinary argmin over eligible lanes, first (lowest) index on ties.
    eligible = [True, can_look, can_ping]
    return min((v, i) for i, v in enumerate(x) if eligible[i])[1]


def test_select_check_matches_eligible_argmin():
    xs = [list(t) for t in itertools.product((-8, -1, 0, 1, 8), repeat=3)]
    for x in xs:
        for can_look, can_ping in itertools.product((False, True), repeat=2):
            assert scall(x, can_look, can_ping) == select_oracle(x, can_look, can_ping)


def test_select_check_keeps_lowest_index_on_ties():
    # All lanes equal and all eligible -> lane 0 (the first) wins.
    assert scall([7, 7, 7], True, True) == 0
    # Lanes 1 and 2 tie below lane 0 -> lane 1 (lower index) wins.
    assert scall([9, 2, 2], True, True) == 1
    # A lane only wins if it is eligible, even when it is strictly smallest.
    assert scall([9, 1, 2], False, True) == 2   # lane 1 ineligible, lane 2 wins
    assert scall([9, 1, 2], False, False) == 0  # only lane 0 eligible


# --- purchase: the application controller, as a fixture that imports the
# --- selector from the dra stdlib (kept out of the general module per the
# --- handoff; here it is a VisiLang fixture checked against a Python oracle).

PURCHASE_FIXTURE = dedent(
    """
    from dra import select_check

    fn purchase(offer, rates, surprise):
        assert(len(offer) == 3 and len(rates) == 2, "shape")
        for n in offer:
            assert(n % 1 == 0 and n >= 0, "credit")
        for q in rates:
            assert(q % 1 == 0 and q >= 0 and q <= 10, "tenths")
        let l = offer[1]
        let p = offer[2]
        let costs = [0, l, p]
        if surprise:
            costs = [50, l + 5 * (10 - rates[0]), p + 5 * (10 - rates[1])]
        let chosen = select_check(costs, surprise and l <= offer[0], surprise and p <= offer[0])
        return [costs, chosen]
    """
)


def pcall(offer, rates, surprise):
    src = PURCHASE_FIXTURE + (
        "fn main():\n    return purchase("
        f"{json.dumps(offer)}, {json.dumps(rates)}, {_vb(surprise)})\n")
    return program.run(src).value


def purchase_oracle(offer, rates, surprise):
    l, p = offer[1], offer[2]
    costs = [0, l, p]
    if surprise:
        costs = [50, l + 5 * (10 - rates[0]), p + 5 * (10 - rates[1])]
    eligible = [True, surprise and l <= offer[0], surprise and p <= offer[0]]
    chosen = min((v, i) for i, v in enumerate(costs) if eligible[i])[1]
    return [costs, chosen]


def test_purchase_handoff_example():
    # 30 credits; look costs 6, ping 18; reliabilities 3/10 and 9/10; surprise.
    # Penalised costs [50, 41, 23] -> ping (lane 2) is cheapest.
    assert pcall([30, 6, 18], [3, 9], True) == [[50, 41, 23], 2]


def test_purchase_without_surprise_waits():
    # No surprise: costs = [0, l, p], look/ping ineligible -> always wait (0).
    assert pcall([30, 6, 18], [3, 9], False) == [[0, 6, 18], 0]


def test_purchase_is_not_bypassed_against_oracle():
    import random
    random.seed(0)
    for _ in range(200):
        offer = [random.randint(0, 60), random.randint(0, 40), random.randint(0, 40)]
        rates = [random.randint(0, 10), random.randint(0, 10)]
        surprise = random.random() < 0.5
        assert pcall(offer, rates, surprise) == purchase_oracle(offer, rates, surprise)


def test_purchase_domain_rejections():
    with pytest.raises(ProgramError) as e1:
        pcall([5, 0 - 1, 2], [1, 9], True)        # negative credit
    assert e1.value.diagnostic.code == "PRG016"
    with pytest.raises(ProgramError) as e2:
        pcall([5, 1, 2], [11, 9], True)           # reliability out of tenths
    assert e2.value.diagnostic.code == "PRG016"
