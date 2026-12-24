import itertools
import math
import random

import pytest
from abcvoting import abcrules, scores

from abcvoting.clones import (
    CloneClasses,
    CompactCommittee,
    sorted_compact_committees,
)
from abcvoting.preferences import Profile, Voter

# rules that use clone classes
CLONE_AWARE_RULES = [
    ("seqpav", "standard"),
    ("seqslav", "standard"),
    ("seqcc", "standard"),
    ("seqgeom3", "standard"),
    ("revseqpav", "standard"),
    ("revseqcc", "standard"),
    ("seqphragmen", "standard-fractions"),
    ("seqphragmen", "float-fractions"),
    ("maximin-support", "nx-max-flow"),
    ("equal-shares", "standard-fractions"),
    ("equal-shares-with-av-completion", "standard-fractions"),
    ("equal-shares-without-completion", "standard-fractions"),
    ("phragmen-enestroem", "standard-fractions"),
    ("consensus-rule", "standard-fractions"),
]

FAST_CLONE_AWARE_RULES = [
    (rule_id, algorithm)
    for rule_id, algorithm in CLONE_AWARE_RULES
    if rule_id != "maximin-support"  # LP-based, slower
]


# party {0..5} is approved by 3 voters, party {6..11} by 2 voters
def two_party_profile():
    profile = Profile(num_cand=12)
    profile.add_voters([set(range(6))] * 3 + [set(range(6, 12))] * 2)
    return profile


def random_profile(rng):
    num_cand = rng.randint(2, 7)
    pool = [
        set(rng.sample(range(num_cand), rng.randint(0, num_cand)))
        for _ in range(rng.randint(1, 3))
    ]

    profile = Profile(num_cand)
    for _ in range(rng.randint(1, 6)):
        approved = (
            rng.choice(pool)
            if rng.random() < 0.7
            else set(rng.sample(range(num_cand), rng.randint(0, num_cand)))
        )
        profile.add_voter(Voter(approved, weight=rng.choice([1, 1, 2, 3])))
    committeesize = rng.randint(1, num_cand)
    return profile, committeesize


def test_clone_classes_partition():
    profile = Profile(num_cand=7)
    profile.add_voters([{0, 2, 4}, {0, 2, 4, 5}, {1, 3}])
    clone_classes = CloneClasses(profile)  # candidate 6 is approved by noone, forms its own class

    assert clone_classes.classes == ((0, 2, 4), (1, 3), (5,), (6,))
    assert clone_classes.class_of[4] == (0, 2, 4)
    assert clone_classes.class_of[3] == (1, 3)
    assert len(clone_classes) == 4
    assert list(clone_classes) == list(clone_classes.classes)
    assert clone_classes.has_clones()
    assert str(clone_classes) == "{0, 2, 4} | {1, 3} | {5} | {6}"


def test_clone_classes_unapproved_candidates_are_clones():
    profile = Profile(num_cand=5)
    profile.add_voters([{0}])
    assert CloneClasses(profile).classes == ((0,), (1, 2, 3, 4))


def test_clone_classes_ignore_weights():
    # identical approver sets imply identical weights, so weights cannot separate clones
    profile = Profile(num_cand=4)
    profile.add_voters([Voter({0, 1}, weight=5), Voter({2, 3}, weight=1)])
    assert CloneClasses(profile).classes == ((0, 1), (2, 3))


def test_clone_classes_without_clones():
    profile = Profile(num_cand=3)
    profile.add_voters([{0}, {1}, {2}])
    clone_classes = CloneClasses(profile)
    assert not clone_classes.has_clones()
    assert list(clone_classes.expand((0, 2))) == [(0, 2)]


def test_clone_classes_fixed_candidates():
    profile = Profile(num_cand=4)
    profile.add_voter({0, 1, 2, 3})
    clone_classes = CloneClasses(profile, candidates=[0, 1, 3])
    assert clone_classes.classes == ((0, 1, 3),)
    assert 2 not in clone_classes.class_of
    assert not clone_classes.is_next(2, set())  # fixed candidates are never added
    assert not clone_classes.is_last(2, {2})  # ... nor removed
    # fixed candidate 2 stays, one of {0, 1, 3} is chosen
    assert sorted(clone_classes.expand((2, 3))) == [(0, 2), (1, 2), (2, 3)]


def test_is_next_and_is_last():
    profile = Profile(num_cand=5)
    profile.add_voters([{0, 2, 4}])
    clone_classes = CloneClasses(profile)
    assert clone_classes.is_next(0, set())
    assert not clone_classes.is_next(2, set())
    assert clone_classes.is_next(2, {0})
    assert not clone_classes.is_next(0, {0})  # already selected
    assert not clone_classes.is_next(4, {0})
    assert clone_classes.is_next(1, {0})  # different class
    assert clone_classes.is_last(2, {0, 2})
    assert not clone_classes.is_last(0, {0, 2})
    assert not clone_classes.is_last(4, {0, 2})  # not selected
    assert clone_classes.is_last(4, {0, 2, 4})


def test_canonical_and_expand():
    profile = Profile(num_cand=6)
    profile.add_voters([{0, 2, 4}, {0, 2, 4, 5}, {1, 3}])
    clone_classes = CloneClasses(profile)
    # all clones of a committee share the canonical representative
    for committee in [(0, 1, 2), (2, 3, 4), (0, 3, 4)]:
        assert clone_classes.canonical(committee) == (0, 1, 2)
    expanded = list(clone_classes.expand((2, 3, 4)))
    assert expanded[0] == (0, 1, 2)  # canonical representative first
    assert len(expanded) == len(set(expanded)) == 6
    assert set(expanded) == {
        tuple(sorted(pair + (single,)))
        for pair in itertools.combinations((0, 2, 4), 2)
        for single in (1, 3)
    }


# compact committee tests


def test_compact_committee_basic():
    compact = CompactCommittee([7], [((0, 1, 2), 2), ((3, 4), 1)])
    assert compact.committeesize == 4
    assert compact.num_committees() == len(compact) == 6
    assert compact.representative() == {0, 1, 3, 7}
    committees = list(compact)
    assert len(committees) == 6
    assert all(len(committee) == 4 and 7 in committee for committee in committees)
    assert str(compact) == "{7} + 2 of {0, 1, 2} + 1 of {3, 4}"
    assert compact.str_names("abcdefgh") == "{h} + 2 of {a, b, c} + 1 of {d, e}"


def test_compact_committee_normalization():
    # choosing 0 of a group is dropped, choosing all of a group makes them fixed
    compact = CompactCommittee([], [((5, 6), 0), ((3, 2), 2), ((0, 1, 4), 1)])
    assert compact.fixed == frozenset({2, 3})
    assert compact.parts == (((0, 1, 4), 1),)
    assert compact == CompactCommittee([2, 3], [((4, 1, 0), 1)])
    assert hash(compact) == hash(CompactCommittee([2, 3], [((4, 1, 0), 1)]))
    assert compact != CompactCommittee([2, 3], [((0, 1, 4), 2)])


def test_compact_committee_single_committee():
    compact = CompactCommittee([3, 1])
    assert compact.num_committees() == 1
    assert list(compact) == [{1, 3}]
    assert str(compact) == "{1, 3}"
    assert str(CompactCommittee()) == "{}"


def test_compact_committee_contains():
    compact = CompactCommittee([7], [((0, 1, 2), 2), ((3, 4), 1)])
    assert {0, 2, 4, 7} in compact
    assert (1, 2, 3, 7) in compact
    assert {0, 2, 4} not in compact  # fixed candidate missing
    assert {0, 1, 2, 7} not in compact  # wrong num from group
    assert {0, 2, 4, 7, 9} not in compact  # candidate outside of all groups
    assert {0, 3, 4, 7} not in compact


def test_compact_committee_large_family_is_not_listed():
    compact = CompactCommittee([], [(tuple(range(60)), 30)])
    assert compact.num_committees() == math.comb(60, 30)  # over 10^17
    assert set(range(30, 60)) in compact


@pytest.mark.parametrize(
    "fixed, parts",
    [
        ([0], [((0, 1), 1)]),  # group overlaps fixed candidates
        ([], [((0, 1), 1), ((1, 2), 1)]),  # groups overlapping
        ([], [((0, 1), 3)]),  # too many candidates
        ([], [((0, 1), -1)]),
    ],
)
def test_compact_committee_invalid(fixed, parts):
    with pytest.raises(ValueError):
        CompactCommittee(fixed, parts)


# seq rules with clones tests
@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
def test_issue72_example(rule_id, algorithm):
    # 10 clones, 10 seats
    profile = Profile(num_cand=10)
    profile.add_voter(set(range(10)))
    committees = abcrules.compute(rule_id, profile, 10, algorithm=algorithm, resolute=False)
    assert committees == [set(range(10))]


@pytest.mark.parametrize("scorefct_id", ["pav", "slav", "cc"])
def test_seq_thiele_searches_over_multisets(scorefct_id, monkeypatch):
    # 8 clones, 6 seats, need 6 score calculations
    profile = Profile(num_cand=8)
    profile.add_voter(set(range(8)))

    score_calls = 0
    original = scores.marginal_thiele_scores_add

    def count_scores(*args):
        nonlocal score_calls
        score_calls += 1
        return original(*args)

    monkeypatch.setattr(scores, "marginal_thiele_scores_add", count_scores)
    committees = abcrules.compute_seq_thiele_method(
        scorefct_id, profile, 6, resolute=False, max_num_of_committees=None
    )

    # every choice of 6 out of 8 candidates wins
    expected = []
    for committee in itertools.combinations(range(8), 6):
        expected.append(set(committee))
    assert committees == expected
    assert score_calls == 6


@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
def test_two_parties(rule_id, algorithm):
    profile = two_party_profile()
    committees = abcrules.compute(
        rule_id, profile, 5, algorithm=algorithm, resolute=False, max_num_of_committees=None
    )
    expected = []
    if rule_id in ["seqcc", "revseqcc"]:
        # Chamberlin-Courant only needs one candidate per party
        for committee in itertools.combinations(range(12), 5):
            if min(committee) < 6 <= max(committee):
                expected.append(set(committee))
    else:
        # proportional rules: 3 seats for the first party and 2 for the second
        for first in itertools.combinations(range(6), 3):
            for second in itertools.combinations(range(6, 12), 2):
                expected.append(set(first) | set(second))
    assert len(committees) == len(expected)
    for committee in committees:
        assert committee in expected


@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
def test_resolute_unchanged_with_clones(rule_id, algorithm):
    # 0 and 5 are clones, 1 isnt
    # ties still broken by smallest idx
    profile = Profile(num_cand=6)
    profile.add_voters([{0, 5}, {1}, {0, 1, 5}, {2, 3}, {4}])
    resolute = abcrules.compute(rule_id, profile, 3, algorithm=algorithm, resolute=True)
    first = abcrules.compute(
        rule_id, profile, 3, algorithm=algorithm, resolute=False, max_num_of_committees=1
    )
    every = abcrules.compute(
        rule_id, profile, 3, algorithm=algorithm, resolute=False, max_num_of_committees=None
    )
    assert len(resolute) == 1
    assert resolute[0] in every
    if not rule_id.startswith("revseq"):
        assert first == resolute


@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
@pytest.mark.parametrize("limit", [1, 2, 5, 17])
def test_max_num_of_committees_with_clones(rule_id, algorithm, limit):
    profile = two_party_profile()
    every = abcrules.compute(
        rule_id, profile, 5, algorithm=algorithm, resolute=False, max_num_of_committees=None
    )
    some = abcrules.compute(
        rule_id, profile, 5, algorithm=algorithm, resolute=False, max_num_of_committees=limit
    )
    assert len(some) == limit
    for committee in some:
        assert committee in every


def test_seqphragmen_with_partial_committee_of_clones():
    # candidate 2 is fixed, its clones 0, 1, 3 shouldnt
    # replace it, but they can fill the remaining seats
    profile = Profile(num_cand=5)
    profile.add_voters([{0, 1, 2, 3}])
    committees, detailed_info = abcrules._seqphragmen_irresolute(
        profile,
        committeesize=3,
        algorithm="standard-fractions",
        max_num_of_committees=None,
        partial_committee=[2],
        start_load=[0],
    )
    assert committees == [{0, 1, 2}, {0, 2, 3}, {1, 2, 3}]
    for committee in committees:
        assert tuple(sorted(committee)) in detailed_info["committee_load_pairs"]


# compact output


@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
def test_compact_all_clones(rule_id, algorithm):
    profile = Profile(20)
    profile.add_voter(range(20))
    result = abcrules.compute_compact(rule_id, profile, 10, algorithm=algorithm)
    assert len(result) == 1
    assert str(result[0]) == f"10 of {set(range(20))}"
    assert result[0].num_committees() == math.comb(20, 10)


@pytest.mark.parametrize("rule_id, algorithm", CLONE_AWARE_RULES)
def test_compact_two_parties(rule_id, algorithm):
    result = abcrules.compute_compact(rule_id, two_party_profile(), 5, algorithm=algorithm)
    # number of seats for the larger party
    seats = sorted(len([c for c in comm.representative() if c < 6]) for comm in result)
    if rule_id in ["seqcc", "revseqcc"]:
        assert seats == [1, 2, 3, 4]
    else:
        assert seats == [3]


@pytest.mark.parametrize("rule_id, algorithm", FAST_CLONE_AWARE_RULES)
def test_compact_same_as_compute(rule_id, algorithm):
    rng = random.Random(72)
    for _ in range(40):
        profile, committeesize = random_profile(rng)
        committees = abcrules.compute(
            rule_id,
            profile,
            committeesize,
            algorithm=algorithm,
            resolute=False,
            max_num_of_committees=None,
        )
        result = abcrules.compute_compact(rule_id, profile, committeesize, algorithm=algorithm)
        listed = []
        for compact in result:
            listed += [sorted(comm) for comm in compact]
        assert sorted(listed) == sorted(sorted(comm) for comm in committees)


@pytest.mark.parametrize("rule_id", ["pav", "cc", "monroe", "minimaxav", "trivial"])
def test_compact_not_implemented(rule_id):
    with pytest.raises(NotImplementedError):
        abcrules.compute_compact(rule_id, two_party_profile(), 5)


def test_compact_cand_names():
    profile = Profile(4, cand_names="abcd")
    profile.add_voters([{0, 1, 2}, {3}])
    result = abcrules.compute_compact("seqpav", profile, 3)
    assert len(result) == 1
    assert result[0].str_names(profile.cand_names) == "{d} + 2 of {a, b, c}"