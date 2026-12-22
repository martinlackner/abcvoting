"""
clones = candidates approved by same voters 

a winning committee is still winning if members are replaced by clones  

data structures:
 
- CloneClasses: using clone classes to partition candidates that belong 
to one profile (equivalence classes)
 
- CompactCommittee: group of committees; fixed candidates + k candidates
from other group + ...
"""
 
import itertools
import math
 
from abcvoting.misc import CandidateSet
 
 
def str_set_of_candidates(candset, cand_names=None):
    if cand_names is None:
        return "{" + ", ".join(str(cand) for cand in sorted(candset)) + "}"
    return "{" + ", ".join(str(cand_names[cand]) for cand in sorted(candset)) + "}"
 
 
class CloneClasses:
    # fixed candidate = not in a class / never replaced by a clone
 
    def __init__(self, profile, candidates=None):
        if candidates is None:
            candidates = profile.candidates

        # group candidates that have same approvers
        groups = {}
        for cand in sorted(candidates):
            approvers = []
            for i, voter in enumerate(profile):
                if cand in voter.approved:
                    approvers.append(i)
            key = tuple(approvers)  
            if key not in groups:
                groups[key] = []
            groups[key].append(cand)

        # groups as sorted tuples
        classes = []
        for members in groups.values():
            classes.append(tuple(members))
        classes.sort()
        self.classes = tuple(classes)

        self.class_of = {}
        for members in self.classes:
            for cand in members:
                self.class_of[cand] = members

    def __len__(self):
        return len(self.classes)
 
    def __iter__(self):
        return iter(self.classes)
 
    def __str__(self):
        return " | ".join(str_set_of_candidates(members) for members in self.classes)
 
    def __repr__(self):
        return f"CloneClasses({self.classes})"
 
    def has_clones(self):
        return any(len(members) > 1 for members in self.classes)
 
    # next = smallest member of its class not in committee
    # false if fixed
    def is_next(self, cand, committee):
        members = self.class_of.get(cand)
        if members is None:
            return False
        for member in members:
            if member == cand:
                return cand not in committee
            if member not in committee:
                return False
        return False 
 
    # last = largest member of its class in committee
    # false if fixed
    def is_last(self, cand, committee):
        members = self.class_of.get(cand)
        if members is None:
            return False
        for member in reversed(members):
            if member == cand:
                return cand in committee
            if member in committee:
                return False
        return False  
 
    # get CompactCommittee that comes from a committee
    # by replacing candidates with clones
    def compact(self, committee):
        fixed = []
        num_per_class = {}
        for cand in committee:
            members = self.class_of.get(cand)
            if members is None:
                fixed.append(cand)
            else:
                num_per_class[members] = num_per_class.get(members, 0) + 1
        return CompactCommittee(fixed, num_per_class.items())
 
    # canonical representation 
    # (members with smallest indices per class)
    def canonical(self, committee):
        return tuple(sorted(self.compact(committee).representative()))
 
    # get all committees that comes from a committee
    # by replacing candidates with clones
    def expand(self, committee):
        for expanded in self.compact(committee).iter_tuples():
            yield expanded
 
 
class CompactCommittee:
    # family = all committees that have every cand in fixed
    # and "num"  amount of candidates of group for each (group, num) in parts
    
    # groups are pairwise disjoint and disjoint from fixed
 
    def __init__(self, fixed=(), parts=()):
        fixed = set(fixed)  # candidates that are in every committee
        seen = set(fixed)  # all candidates used so far, to find duplicates
        remaining_parts = []

        for group, num in parts:
            group = tuple(sorted(group))

            # no candidate appear twice
            for cand in group:
                if cand in seen:
                    raise ValueError("Groups of a CompactCommittee must be pairwise disjoint.")
            for cand in group:
                seen.add(cand)

            if num < 0 or num > len(group):
                raise ValueError(f"Cannot choose {num} candidates out of {group}.")

            if num == len(group):
                for cand in group:
                    fixed.add(cand)
            elif num > 0:
                remaining_parts.append((group, num))

        remaining_parts.sort()
        self.fixed = frozenset(fixed)  # a set that cannot be changed
        self.parts = tuple(remaining_parts)
 
    @property
    # size of every committee in the family
    def committeesize(self):
        return len(self.fixed) + sum(num for _, num in self.parts)
 
    # committees in the family
    def num_committees(self):
        total = 1
        for group, num in self.parts:
            total = total * math.comb(len(group), num)  # ways to choose num from group
        return total 

    # one committtee of the family; candidates with smallest indices
    def representative(self):
        committee = list(self.fixed)

        for group, num in self.parts:
            for cand in group[:num]:
                committee.append(cand)
        return CandidateSet(committee)
 
    def iter_tuples(self):
        choices = []
        for group, num in self.parts:
            choices.append(itertools.combinations(group, num))

        # combine every choice from one group with every choice from the others
        for chosen in itertools.product(*choices):
            committee = list(self.fixed)
            for cands in chosen:
                committee.extend(cands)
            committee.sort()
            yield tuple(committee)
 
    def __iter__(self):
        for committee in self.iter_tuples():
            yield CandidateSet(committee)
 
    def __len__(self):
        return self.num_committees()
 
    def __contains__(self, committee):
        committee = set(committee)
        if not self.fixed <= committee:
            return False
        rest = committee - self.fixed
        for group, num in self.parts:
            chosen = rest.intersection(group)
            if len(chosen) != num:
                return False
            rest -= chosen
        return not rest
 
    def __eq__(self, other):
        if not isinstance(other, CompactCommittee):
            return NotImplemented
        return self.fixed == other.fixed and self.parts == other.parts
 
    def __hash__(self):
        return hash((self.fixed, self.parts))
 
    def __repr__(self):
        return f"CompactCommittee(fixed={sorted(self.fixed)}, parts={list(self.parts)})"
 
    def str_names(self, cand_names=None):
        # {a} + 2 of {b, c, d}
        pieces = []

        if self.fixed or not self.parts:
            pieces.append(str_set_of_candidates(self.fixed, cand_names=cand_names))
        for group, num in self.parts:
            pieces.append(f"{num} of {str_set_of_candidates(group, cand_names=cand_names)}")
        return " + ".join(pieces)
 
    def __str__(self):
        return self.str_names()
 
 
def sorted_compact_committees(compact_committees):
    return sorted(compact_committees, key=lambda compact: str(compact.representative()))
 