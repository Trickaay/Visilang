"""L4.7: the `scoreboard` demo app -- an end-to-end VisiLang program on the stdlib.

apps/scoreboard/scoreboard.vl groups players by team (dict.group_by), summarises
each team (math.sum/max_of), ranks them (std.sort_by with a comparator value),
and formats a padded table (text.format/pad_*). It exercises four stdlib modules
together, all resolved from the bundle with no configuration.

Checks: main()'s output against a Python oracle, leaderboard() on an independent
dataset (not bypassed), a clean static build of the entry plus every imported
module, and an end-to-end run through the `visilang run` CLI (exit 0, printed
rows).
"""
from pathlib import Path

from relativity_kernel_dsl import program, program_modules
from relativity_kernel_dsl import visilang_tool

APP = Path(__file__).resolve().parent.parent / "apps" / "scoreboard" / "scoreboard.vl"
SOURCE = APP.read_text(encoding="utf-8")


# ---- Python oracle ----

def oracle_leaderboard(players):
    groups = {}
    for p in players:                      # insertion order = first appearance of each team
        groups.setdefault(p["team"], []).append(p["score"])
    summaries = [(t, sum(ss), max(ss), len(ss)) for t, ss in groups.items()]
    ranked = sorted(summaries, key=lambda r: -r[1])     # stable: ties keep team order
    rows = []
    for i, (team, total, best, size) in enumerate(ranked):
        rows.append(
            "{}. {}  total {}  best {}  ({} players)".format(
                i + 1, team.ljust(7), str(total).rjust(4), best, size))
    return rows


SAMPLE = [
    {"name": "Ann", "team": "red", "score": 7},
    {"name": "Bo", "team": "blue", "score": 5},
    {"name": "Cy", "team": "red", "score": 9},
    {"name": "Di", "team": "blue", "score": 9},
    {"name": "Ed", "team": "green", "score": 4},
    {"name": "Fi", "team": "blue", "score": 2},
]


def test_main_output_matches_oracle():
    got = program.run(SOURCE).value
    assert got == oracle_leaderboard(SAMPLE)


def test_leaderboard_on_independent_dataset_is_not_bypassed():
    # Call the exported leaderboard() with a different dataset built in VisiLang,
    # and compare to the oracle -- so the result is the app's, not the sample's.
    players = [
        {"name": "P1", "team": "x", "score": 3},
        {"name": "P2", "team": "y", "score": 10},
        {"name": "P3", "team": "x", "score": 8},
        {"name": "P4", "team": "z", "score": 10},
        {"name": "P5", "team": "y", "score": 1},
    ]
    vl_players = "[" + ", ".join(
        '{name: "%s", team: "%s", score: %d}' % (p["name"], p["team"], p["score"])
        for p in players) + "]"
    src = SOURCE + f"\nfn run_case():\n    return leaderboard({vl_players})\n"
    got = program.run(src, entry="run_case").value
    assert got == oracle_leaderboard(players)


def test_all_modules_build_clean():
    entry, registry = program_modules.link_all(SOURCE)
    # entry plus the four imported stdlib modules
    assert {"__main__", "std", "math", "text", "dict"} <= set(registry)
    for name, mod in registry.items():
        diags = program.check_program(mod.program, mod.imported_types)
        assert not diags, (name, [d.code for d in diags])


def test_cli_run_prints_leaderboard(capsys):
    code = visilang_tool.main(["run", str(APP)])
    out = capsys.readouterr().out
    assert code == 0
    printed = [ln for ln in out.splitlines() if ln.strip()]
    assert printed == oracle_leaderboard(SAMPLE)
