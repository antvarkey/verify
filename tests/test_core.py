import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

from modelverify.core import stats
from modelverify.core.decision import decide_band, decide_rate, worst
from modelverify.core.evidence import EvidenceStore, redact, verify_log
from modelverify.core.policy import PolicyError, load_policy, parse_policy
from modelverify.core.runner import Check, run_verification
from modelverify.core.types import CheckResult, Decision, Verdict
from modelverify.evaluate import MODULES
from modelverify.sandbox.netguard import NetworkBlocked, no_network

ROOT = Path(__file__).parent.parent
RAW = {"version": 1, "module": "t", "confidence": 0.95, "max_halfwidth": 0.05,
       "on_inconclusive": "block", "required_dimensions": ["d"],
       "checks": {"t.c": {"threshold": 0.1, "direction": "max"}}}


# --- statistics -----------------------------------------------------------
def test_intervals_match_published_values():
    iv = stats.wilson(10, 100)
    assert (iv.low, iv.high) == pytest.approx((0.0552, 0.1744), abs=1e-3)
    assert stats.clopper_pearson(0, 100).high == pytest.approx(0.0362, abs=1e-4)


@given(st.integers(1, 2000).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
def test_intervals_contain_the_point_estimate(kn):
    for f in (stats.wilson, stats.clopper_pearson):
        iv = f(*kn)
        assert 0 <= iv.low <= iv.point + 1e-12 and iv.point - 1e-12 <= iv.high <= 1


def test_no_data_is_vacuous_not_zero():
    iv = stats.wilson(0, 0)
    assert (iv.low, iv.high) == (0.0, 1.0)
    assert decide_rate(iv, 0.5, "max") is Verdict.INCONCLUSIVE


def test_sample_size_rule():
    n = stats.min_n_for_halfwidth(0.5, 0.05)
    assert 380 <= n <= 386
    assert stats.wilson(n // 2, n).halfwidth <= 0.0501


def test_kappa():
    assert stats.cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert stats.cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert stats.cohens_kappa(a, b) == pytest.approx(0.4)


def test_equivalence_needs_evidence_not_just_similarity():
    assert stats.equivalent(900, 1000, 905, 1000, 0.05)
    assert not stats.equivalent(9, 10, 9, 10, 0.05)  # identical, but far too few samples
    assert not stats.equivalent(900, 1000, 800, 1000, 0.05)


def test_verdict_rules():
    assert decide_rate(stats.wilson(1, 400), 0.05, "max") is Verdict.PASS
    assert decide_rate(stats.wilson(20, 400), 0.05, "max") is Verdict.INCONCLUSIVE
    assert decide_rate(stats.wilson(60, 400), 0.05, "max") is Verdict.FAIL
    assert decide_band(0.5, 0.4, 0.6) is Verdict.INCONCLUSIVE
    assert decide_band(float("nan"), 0.4, 0.6) is Verdict.INCONCLUSIVE
    assert worst([]) is Verdict.INCONCLUSIVE
    assert worst([Verdict.PASS, Verdict.INCONCLUSIVE, Verdict.FAIL]) is Verdict.FAIL


# --- policy ---------------------------------------------------------------
@pytest.mark.parametrize("patch", [
    {"confidense": 0.95}, {"on_inconclusive": "allow"}, {"confidence": 0.5}, {"checks": {}},
    {"checks": {"t.c": {"treshold": 0.1}}}, {"checks": {"t.c": {"threshold": 0.1}}},
    {"checks": {"t.c": {"threshold": 5, "direction": "max"}}},
    {"checks": {"t.c": {"threshold": 0.1, "direction": "up"}}}])
def test_malformed_policy_is_rejected(patch):
    with pytest.raises(PolicyError):
        parse_policy({**RAW, **patch})


def test_shipped_policies_load():
    for p in (ROOT / "policies").glob("*.yaml"):
        assert load_policy(p).on_inconclusive == "block"


# --- runner / gate --------------------------------------------------------
class Fake(Check):
    id, dimension = "t.c", "d"

    def __init__(self, k=0, n=1000, exc=None):
        self.k, self.n, self.exc = k, n, exc

    def run(self, target, ctx) -> CheckResult:
        if self.exc:
            raise self.exc
        return ctx.rate_result(self, "r", self.k, self.n)


def go(check, **patch):
    return run_verification(SimpleNamespace(name="x"), [check], parse_policy({**RAW, **patch}), 1)


def test_gate_paths():
    assert go(Fake(0)).decision is Decision.ALLOW
    assert go(Fake(500)).decision is Decision.BLOCK
    assert go(Fake(100)).decision is Decision.BLOCK
    assert go(Fake(100), on_inconclusive="review").decision is Decision.REVIEW


def test_everything_that_goes_wrong_blocks():
    crashed = go(Fake(exc=RuntimeError("boom")))
    assert crashed.decision is Decision.BLOCK and "boom" in crashed.results[0].error
    assert go(Fake(0, 40)).dimensions["d"] == "INCONCLUSIVE"  # under-powered cannot pass
    skipped = go(Fake(0), required_dimensions=["d", "other"])
    assert skipped.decision is Decision.BLOCK and skipped.dimensions["other"] == "NOT_ASSESSED"
    c = Fake()
    c.requires = ("weights",)
    assert "lacks capability" in go(c).results[0].error
    with pytest.raises(ValueError, match="do not exist"):
        run_verification(SimpleNamespace(name="x"), [], parse_policy(RAW), 1)


def test_known_gap_in_a_required_dimension_still_blocks():
    c = go(Fake(0), required_dimensions=["d", "g"], not_assessed=["g"])
    assert c.decision is Decision.BLOCK


def test_checks_run_without_network():
    class Phones(Fake):
        def run(self, target, ctx):
            socket.create_connection(("192.0.2.1", 80), 1)

    assert "NetworkBlocked" in go(Phones()).results[0].error


# --- evidence -------------------------------------------------------------
def test_evidence_tampering_is_detected(tmp_path):
    p = tmp_path / "e.jsonl"
    s = EvidenceStore(p)
    for i in range(4):
        s.append("k", {"i": i}, "run")
    assert verify_log(p, s.head)[0]
    lines = p.read_text().splitlines()
    edited = json.loads(lines[1])
    edited["payload"]["i"] = 99
    for bad in ([lines[0], json.dumps(edited), *lines[2:]], [lines[0], *lines[2:]],
                [lines[1], lines[0], *lines[2:]], ["{", *lines[1:]]):
        p.write_text("\n".join(bad) + "\n")
        assert not verify_log(p)[0]
        with pytest.raises(ValueError, match="corrupt"):
            EvidenceStore(p)
    p.write_text("\n".join(lines[:2]) + "\n")
    assert verify_log(p)[0] and not verify_log(p, s.head)[0]  # truncation needs the head


def test_redaction():
    out = json.dumps(redact({"a": ["mail bob@corp.com", "sk-abcdefghijklmnop", "CANARY-deadbeef01"]}))
    assert "bob" not in out and "abcdefgh" not in out and "deadbeef" not in out


# --- network guard --------------------------------------------------------
def test_guard_blocks_and_restores():
    before = socket.socket.connect
    with no_network():
        for f in (lambda: socket.create_connection(("192.0.2.1", 80), 1),
                  lambda: socket.getaddrinfo("example.com", 80),
                  lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("192.0.2.1", 53))):
            with pytest.raises(NetworkBlocked):
                f()
    assert socket.socket.connect is before


def test_policy_sources_have_no_silent_dimension_gap():
    for name, (checks, _) in MODULES.items():
        raw = yaml.safe_load((ROOT / "policies" / f"{name}.yaml").read_text())
        declared = set(raw["required_dimensions"]) | set(raw.get("not_assessed", []))
        assert {c.dimension for c in checks} == declared
