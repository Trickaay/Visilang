"""Bundled standard library for the VisiLang 'program' profile (L4).

The standard library is written *in VisiLang itself*, which the language is now
expressive enough to support: first-class function values (L3.4/L3.8), modules
with `export` (L1.4), and the collection/loop forms of L1. Each module's source
is embedded here as a string and offered to the module linker as a fallback (see
`program_modules._make_resolver`): `from std import map` resolves to the `std`
entry below when the user's own modules do not define it.

Embedding the source (rather than shipping `.vl` data files) keeps the library in
an ordinary importable module, so it resolves identically whether the toolchain is
run from source or installed -- and it requires no packaging/data-file wiring,
which matters because the delivery `pyproject.toml` is a frozen checkpoint file.

User modules take precedence: a user module named `std` shadows this one, so the
library never silently overrides a program's own code.

L4.1 -- `std`: list higher-order functions.
  map(xs, f)          -> [f(x) for x in xs]
  filter(xs, pred)    -> [x for x in xs if pred(x)]
  reduce(xs, f, init) -> f(... f(f(init, x0), x1) ..., xn)   (left fold)

L4.2 -- `math`: numeric helpers, all expressible in VisiLang.
  abs/sign/min/max/clamp         -- comparisons
  floor/ceil                     -- built on the truncating int()
  pow(base, exp)                 -- integer exponent, by repeated multiply
  sum/product/min_of/max_of      -- list aggregates
  sqrt(x)                        -- Newton's method (float approximation)
"""
from __future__ import annotations

# name -> VisiLang source. Kept as a plain dict so the resolver can offer any
# bundled module by name without filesystem access.
STDLIB: dict = {
    "std": '''\
# VisiLang standard library -- list higher-order functions (L4.1).
# Written in VisiLang: each takes a function *value* and applies it per element.

# Apply `f` to every element, returning a new list of the results.
export fn map(xs, f):
    let out = []
    for x in xs:
        push(out, f(x))
    return out

# Keep only the elements for which `pred` returns true.
export fn filter(xs, pred):
    let out = []
    for x in xs:
        if pred(x):
            push(out, x)
    return out

# Left fold: thread `acc` through `f(acc, x)` over the list, starting at `init`.
export fn reduce(xs, f, init):
    let acc = init
    for x in xs:
        acc = f(acc, x)
    return acc

# A new list with the elements of `xs` in reverse order.
export fn reverse(xs):
    let out = []
    let i = len(xs) - 1
    while i >= 0:
        push(out, xs[i])
        i = i - 1
    return out

# A new list: the elements of `xs` followed by the elements of `ys`.
export fn concat(xs, ys):
    let out = []
    for x in xs:
        push(out, x)
    for y in ys:
        push(out, y)
    return out

# The sublist xs[start:end] (end exclusive). Bounds are clamped to [0, len],
# so out-of-range indices give the overlap rather than an error, and start >= end
# gives the empty list.
export fn slice(xs, start, end):
    let n = len(xs)
    let lo = start
    if lo < 0:
        lo = 0
    let hi = end
    if hi > n:
        hi = n
    let out = []
    let i = lo
    while i < hi:
        push(out, xs[i])
        i = i + 1
    return out

# Insert `x` into an already-sorted list before the first element that `less`
# ranks after it. Private helper for the sorts; keeps equal elements in order.
fn insert_by(sorted, x, less):
    let out = []
    let placed = false
    for y in sorted:
        if not placed and less(x, y):
            push(out, x)
            placed = true
        push(out, y)
    if not placed:
        push(out, x)
    return out

# Stable sort by a caller-supplied comparator: `less(a, b)` is true when `a`
# should come before `b`. Functional insertion sort (no in-place list writes).
export fn sort_by(xs, less):
    let acc = []
    for x in xs:
        acc = insert_by(acc, x, less)
    return acc

# Ascending order via `<` (numbers or strings). Private default comparator.
fn ascending(a, b):
    return a < b

# Stable ascending sort. `sort` is just `sort_by` with the default comparator --
# the ordering is a function value, so one algorithm serves every key.
export fn sort(xs):
    return sort_by(xs, ascending)
''',
    "math": '''\
# VisiLang standard library -- numeric helpers (L4.2).
# Everything here is expressible with the language's own arithmetic; the
# interpreter gains nothing. sqrt is a Newton's-method float approximation.

# Absolute value.
export fn abs(x):
    if x < 0:
        return 0 - x
    return x

# -1, 0 or 1 according to the sign of x.
export fn sign(x):
    if x > 0:
        return 1
    if x < 0:
        return 0 - 1
    return 0

# The larger / smaller of two values.
export fn max(a, b):
    if a > b:
        return a
    return b

export fn min(a, b):
    if a < b:
        return a
    return b

# Constrain x to the inclusive range [lo, hi].
export fn clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

# Largest integer <= x. int() truncates toward zero, so a negative value with a
# fractional part (where float(int(x)) > x) rounds one further down.
export fn floor(x):
    let t = int(x)
    if float(t) > x:
        return t - 1
    return t

# Smallest integer >= x, by the mirror argument.
export fn ceil(x):
    let t = int(x)
    if float(t) < x:
        return t + 1
    return t

# base raised to a non-negative integer exponent, by repeated multiplication.
# A negative exponent is rejected (PRG016) rather than silently returning the
# empty product 1; a fractional exponent is rejected by range() (PRG003).
export fn pow(base, exp):
    assert(exp >= 0, "pow requires a non-negative exponent")
    let result = 1
    for i in range(exp):
        result = result * base
    return result

# Sum / product of a list of numbers (empty -> 0 / 1).
export fn sum(xs):
    let total = 0
    for x in xs:
        total = total + x
    return total

export fn product(xs):
    let total = 1
    for x in xs:
        total = total * x
    return total

# Largest / smallest element of a NON-EMPTY list.
export fn max_of(xs):
    let best = xs[0]
    for x in xs:
        if x > best:
            best = x
    return best

export fn min_of(xs):
    let best = xs[0]
    for x in xs:
        if x < best:
            best = x
    return best

# Square root by Newton's method (float approximation). x must be >= 0.
# The seed is chosen at or above the true root (x for x >= 1, else 1), so the
# iteration decreases monotonically to the root; it stops as soon as a step no
# longer decreases the guess (converged to about one unit in the last place).
# The step cap is only a safety net -- every finite input converges well within
# it (worst case a few hundred steps at the extremes of the float range), so a
# large or tiny magnitude no longer silently fails to converge.
export fn sqrt(x):
    assert(x >= 0, "sqrt requires a non-negative number")
    if x == 0:
        return 0.0
    let guess = x
    if guess < 1.0:
        guess = 1.0
    let steps = 0
    let done = false
    while not done:
        let next_guess = (guess + x / guess) / 2.0
        if next_guess >= guess:
            done = true
        guess = next_guess
        steps = steps + 1
        if steps > 1100:
            done = true
    return guess
''',
    "dra": '''\
# VisiLang standard library -- DRA core algebra (L4.3), the mathematical
# foundation VisiLang exists to express. Plain VisiLang, exact integer
# arithmetic, no host numeric hook.
#
# The skew operator on a 3-lane triple [x, y, z]:
#     A = [[ 0, 1, -1],
#          [-1, 0,  1],
#          [ 1, -1, 0]]
#     A . x = [y - z, z - x, x - y]
# Lane (axis) order is part of the call contract. A annihilates the constant
# direction (A . [1,1,1] = [0,0,0]), so a triple separates into a *contrast*
# A . x and a *common component* s = x + y + z that A cannot see.

# The cyclic difference A . x. Measures lane contrasts; drops the common level.
export fn cycle(x):
    assert(len(x) == 3, "three lanes")
    return [x[1] - x[2], x[2] - x[0], x[0] - x[1]]

# Split a triple into [contrast, common]: the part A keeps and the part it
# annihilates. Together they carry the whole triple with nothing lost.
export fn encode(x):
    let d = cycle(x)
    return [d, x[0] + x[1] + x[2]]

# Reconstruct 3*x from a contrast d and a common component s, exactly and
# without dividing: the algebra gives 3x = s*1 - A.d, so each lane is s minus
# the corresponding lane of cycle(d). Staying at 3x keeps everything integer.
export fn numerator(d, s):
    let a = cycle(d)
    return [s - a[0], s - a[1], s - a[2]]

# Euclidean dot product of two 3-lane vectors.
export fn dot3(x, y):
    assert(len(x) == 3 and len(y) == 3, "three lanes")
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]

# -- bounded exponentials (experimental; domains fixed until production use) --

# Exact bounded integer power by repeated squaring. Reads the binary digits of
# the exponent: O(log n) multiplies, every one an integer, so the result is
# exact. 0 ** 0 is the empty product, 1. Domain: integer inputs (the `% 1`
# checks type-gate to PRG003 because % is integer-only), 0 <= n <= 128,
# |base| <= 1000000 (PRG016) -- bounded so the result cannot grow without limit.
export fn powi(base, n):
    assert(base % 1 == 0 and n % 1 == 0, "integer inputs")
    assert(n >= 0 and n <= 128, "exponent domain")
    assert(base >= 0 - 1000000 and base <= 1000000, "base domain")
    let b = base
    let e = n
    let p = 1
    while e > 0:
        if e % 2 == 1:
            p = p * b
        e = int(e / 2)
        if e > 0:
            b = b * b
    return p

# Scalar exponential on the unit interval by its Taylor series (18 terms beyond
# the constant). A float approximation, accurate to ~1e-15 on [-1, 1]; no range
# reduction, so the domain is asserted (PRG016) rather than silently extended.
export fn exp_small(x):
    assert(x >= 0.0 - 1.0 and x <= 1.0, "unit interval")
    let term = 1.0
    let total = 1.0
    for j in range(18):
        term = term * x / (j + 1)
        total = total + term
    return total

# Apply the matrix exponential exp(t A) to a 3-lane vector, where A is the skew
# operator of `cycle`. Each term acts A on the previous term and scales by t/j,
# giving (t^j / j!) A^j x; the sum is exp(tA) x truncated at 20 terms. Because
# A rotates the plane orthogonal to [1,1,1] (eigenvalues +-i sqrt 3), this is a
# rotation by angle sqrt(3) t that preserves the common component and the norm.
# Domain (PRG016): |t| <= 0.5, three lanes, each component in [-100, 100].
export fn spin(x, t):
    assert(t >= 0.0 - 0.5 and t <= 0.5, "spin interval")
    assert(len(x) == 3, "three lanes")
    for v in x:
        assert(v >= 0 - 100 and v <= 100, "input box")
    let term = x
    let y = x
    for j in range(20):
        let d = cycle(term)
        let f = t / (j + 1)
        term = [f * d[0], f * d[1], f * d[2]]
        y = [y[0] + term[0], y[1] + term[1], y[2] + term[2]]
    return y

# -- cyclic selector: pick the lowest-cost eligible lane of a 3-lane vector --

# Choose a lane (0, 1 or 2) of x by the cyclic contrasts d = cycle(x), returning
# the index of the smallest value among the *eligible* lanes. Lane 0 is always
# eligible; lane 1 only if can_look, lane 2 only if can_ping. Reading contrasts
# against zero (d[2] > 0 means x[0] > x[1], and so on) rather than comparing
# values directly ties ordinary argmin everywhere; the strict comparisons keep
# the first (lowest-index) lane on a tie, so no separate tie-break is needed.
export fn select_check(x, can_look, can_ping):
    let d = cycle(x)
    if can_look and d[2] > 0:
        if can_ping and d[0] > 0:
            return 2
        return 1
    if can_ping and d[1] < 0:
        return 2
    return 0
''',
    "text": '''\
# VisiLang standard library -- string formatting (L4.5). Built on the string
# builtins (split, str, len, concatenation); the interpreter gains nothing.

# `s` repeated `n` times (n >= 0). repeat(s, 0) is the empty string.
export fn repeat(s, n):
    assert(n >= 0, "repeat count must be non-negative")
    let out = ""
    for i in range(n):
        out = out + s
    return out

# Left-pad `s` with the single character `fill` until it is `width` long. If `s`
# is already at least `width`, it is returned unchanged (never truncated).
export fn pad_left(s, width, fill):
    assert(len(fill) == 1, "fill must be a single character")
    let out = s
    while len(out) < width:
        out = fill + out
    return out

# Right-pad `s` with the single character `fill` until it is `width` long.
export fn pad_right(s, width, fill):
    assert(len(fill) == 1, "fill must be a single character")
    let out = s
    while len(out) < width:
        out = out + fill
    return out

# Fill `{}` placeholders in `template`, left to right, with str() of each value.
# Splitting on "{}" yields one more part than there are placeholders, so the
# value count must be exactly len(parts) - 1. "{}" is always a placeholder (no
# escape form in this reference formatter).
export fn format(template, values):
    let parts = split(template, "{}")
    assert(len(parts) == len(values) + 1, "placeholder count must match values")
    let out = parts[0]
    let i = 0
    for v in values:
        out = out + str(v) + parts[i + 1]
        i = i + 1
    return out
''',
    "dict": '''\
# VisiLang standard library -- map (dictionary) helpers (L4.6). Built on the map
# builtins (map_new/map_set/map_get/map_has/map_keys/map_items); the interpreter
# gains nothing. Records are immutable with static field access, so the reusable
# table helpers live on maps.

# Build a map from a list of {key, value} records -- the inverse of map_items.
export fn from_pairs(pairs):
    let out = map_new()
    for p in pairs:
        map_set(out, p.key, p.value)
    return out

# A new map with the entries of `a` overlaid by those of `b` (b wins on conflict).
export fn merge(a, b):
    let out = map_new()
    for k in map_keys(a):
        map_set(out, k, map_get(a, k))
    for k in map_keys(b):
        map_set(out, k, map_get(b, k))
    return out

# A new map swapping keys and values. Values become keys, so they must be valid
# keys (int or str, enforced by map_set); a later duplicate value wins.
export fn invert(m):
    let out = map_new()
    for k in map_keys(m):
        map_set(out, map_get(m, k), k)
    return out

# Count occurrences of each element of `xs`, returning a map element -> count.
# Elements must be valid map keys (int or str).
export fn count_values(xs):
    let out = map_new()
    for x in xs:
        if map_has(out, x):
            map_set(out, x, map_get(out, x) + 1)
        else:
            map_set(out, x, 1)
    return out

# Group the elements of `xs` by key(x): a map from each key to the list of
# elements that produced it, in input order. The bucket list is stored once and
# then grown in place (a map-stored list is a reference), so no re-insert.
export fn group_by(xs, key):
    let out = map_new()
    for x in xs:
        let k = key(x)
        if map_has(out, k):
            let bucket = map_get(out, k)
            push(bucket, x)
        else:
            map_set(out, k, [x])
    return out
''',
    "option": '''\
# VisiLang standard library -- the Option type (L4.8): a value that is either
# present (Some) or absent (None). Built on tagged values (L3.5) and exhaustive
# `match` (L3.11); the exported type lets callers match exhaustively too (L3.12).
# This is the stdlib's first use of the language's own type system.

export type Option = Some | None

# Constructors. none() is the absent case; the language has no `none` literal, so
# it is a nullary tagged value.
export fn some(x):
    return tagged("Some", x)

export fn none():
    return tagged("None")

# Predicates.
export fn is_some(o):
    return is_tag(o, "Some")

export fn is_none(o):
    return is_tag(o, "None")

# The contained value, or `default` when absent. Every combinator below matches
# exhaustively -- the checker proves both variants are handled.
export fn unwrap_or(o, default):
    match o:
        Some(v):
            return v
        None:
            return default

# Transform the contained value, staying inside Option: Some(f(v)) or None.
export fn option_map(o, f):
    match o:
        Some(v):
            return some(f(v))
        None:
            return none()

# Monadic bind: chain a function that itself returns an Option, without nesting.
export fn and_then(o, f):
    match o:
        Some(v):
            return f(v)
        None:
            return none()

# Keep the value only if it satisfies `pred`, else collapse to None.
export fn keep_if(o, pred):
    match o:
        Some(v):
            if pred(v):
                return some(v)
            return none()
        None:
            return none()
''',
    "result": '''\
# VisiLang standard library -- the Result type (L4.9): a computation that either
# succeeded with a value (Ok) or failed with a reason (Err). Option's sibling,
# built on tagged values (L3.5) and exhaustive `match` (L3.11); the difference is
# that the failure case carries a payload (the error), so it can explain itself.

export type Result = Ok | Err

# Constructors.
export fn ok(x):
    return tagged("Ok", x)

export fn err(e):
    return tagged("Err", e)

# Predicates.
export fn is_ok(r):
    return is_tag(r, "Ok")

export fn is_err(r):
    return is_tag(r, "Err")

# The success value, or `default` when the result is an error.
export fn unwrap_or(r, default):
    match r:
        Ok(v):
            return v
        Err(e):
            return default

# The error, or `default` when the result is a success.
export fn unwrap_err_or(r, default):
    match r:
        Ok(v):
            return default
        Err(e):
            return e

# Transform the success value, leaving an error untouched.
export fn result_map(r, f):
    match r:
        Ok(v):
            return ok(f(v))
        Err(e):
            return err(e)

# Transform the error, leaving a success untouched (add context to a failure).
export fn map_err(r, f):
    match r:
        Ok(v):
            return ok(v)
        Err(e):
            return err(f(e))

# Monadic bind: chain a step that itself returns a Result, short-circuiting on
# the first Err (which carries its reason straight through to the end).
export fn and_then(r, f):
    match r:
        Ok(v):
            return f(v)
        Err(e):
            return err(e)
''',
}

__all__ = ("STDLIB",)
