import itertools
import math

import pytest

from abcvoting.clones import (
    CloneClasses,
    CompactCommittee,
    sorted_compact_committees,
)
from abcvoting.preferences import Profile, Voter


def test_clone_classes_partition():
    profile = Profile(num_cand=7)
    profile.add_voters([{0, 2, 4}, {0, 2, 4, 5}, {1, 3}])
    clone_classes = CloneClasses(profile) # candidate 6 is approved by noone, forms its own class
    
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
        ([], [((0, 1), 1), ((1, 2), 1)]),  #groups overlapping
        ([], [((0, 1), 3)]),  # too many candidates 
        ([], [((0, 1), -1)]),
    ],
)
def test_compact_committee_invalid(fixed, parts):
    with pytest.raises(ValueError):
        CompactCommittee(fixed, parts)