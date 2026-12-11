#!/usr/bin/env python3
"""Public finite-order residues of the EDS normalizer using known point division.

For d | p-1 and d | m^2, the raw normalizer identity gives
Phi(P)^((p-1)/d) = psi_m([m^-1]P)^((p-1)/d).
This never evaluates an unknown-index division polynomial. Factoring d by trial
division, setup, known scalar multiplication, and recurrence work are charged.
Small d does not guarantee a sufficiently strong Fourier signal.
"""

import argparse
from math import gcd
import json
from pathlib import Path

from eds_public_audit import DivisionValues
from fourier_phase_oracle import recover_with_feature
from relation_oracle import read_instance


def factor_order(order):
    if type(order) is not int or order<2:
        raise ValueError('residue order must be an integer at least two')
    remaining=order;prime=2;factors={};trials=0
    while prime*prime<=remaining:
        trials+=1;power=0
        while remaining%prime==0:
            remaining//=prime;power+=1
        if power:factors[prime]=power
        prime=3 if prime==2 else prime+2
    if remaining>1:factors[remaining]=1
    return factors,trials


def square_multiple(order):
    """Least positive m for which order divides m^2; factoring work is not free."""
    factors,_=factor_order(order);m=1
    for prime,power in factors.items():m*=prime**((power+1)//2)
    return m


class NormalizerResidue:
    """Evaluator on an already validated odd prime-order, cofactor-one curve."""
    def __init__(self,curve,arithmetic,residue_order=2):
        self.factors,self.factor_trials=factor_order(residue_order)
        if curve.order<5 or gcd(curve.order,curve.p-1)!=1:
            raise ValueError('the normalizer requires r >= 5 and gcd(r,p-1)=1')
        if (curve.p-1)%residue_order:
            raise ValueError('residue order must divide p-1')
        self.curve,self.arithmetic,self.residue_order=curve,arithmetic,residue_order
        self.multiplier=1
        for prime,power in self.factors.items():self.multiplier*=prime**((power+1)//2)
        self.inverse_multiplier=pow(self.multiplier,-1,curve.order)
        self.exponent=(curve.p-1)//residue_order
        self.calls=self.finite_calls=self.division_steps=0

    def __call__(self,point):
        self.calls+=1
        if point is None:return 0
        if not self.curve.contains(point) or not point[1]:
            raise ValueError('a finite point in the validated odd-order subgroup is required')
        divided=self.arithmetic.mul(self.inverse_multiplier,point)
        values=DivisionValues(self.curve,divided)
        value=values.value(self.multiplier)
        if not value:raise ValueError('known division value unexpectedly vanished')
        self.division_steps+=values.steps;self.finite_calls+=1
        return pow(value,self.exponent,self.curve.p)

    def metadata(self):
        return dict(residue_order=self.residue_order,division_index=self.multiplier,
                    known_scalar=self.inverse_multiplier,field_exponent=self.exponent,
                    factorization=self.factors,factor_trial_divisors=self.factor_trials,
                    calls=self.calls,finite_calls=self.finite_calls,
                    division_recurrence_steps=self.division_steps,
                    residue_exponentiations=self.finite_calls,labelled_setup_points=0)


class ResidueSetFeature:
    """A fixed public membership predicate on the residue value, zero at O."""
    def __init__(self,curve,arithmetic,residue_order=2,accepted=(1,)):
        self.residue=NormalizerResidue(curve,arithmetic,residue_order)
        accepted=tuple(accepted)
        if any(type(v) is not int or not 0<v<curve.p or pow(v,residue_order,curve.p)!=1
               for v in accepted):
            raise ValueError('accepted values must be d-th roots of unity in F_p')
        self.accepted=frozenset(accepted)
        self.membership_checks=len(accepted)

    def __call__(self,point):
        value=self.residue(point)
        return 0 if value==0 else 1 if value in self.accepted else -1

    def metadata(self):
        return dict(self.residue.metadata(),name='normalizer_residue_set',
                    accepted_residues=sorted(self.accepted),
                    setup_membership_checks=self.membership_checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--residue-order',type=int,default=2)
    parser.add_argument('--accepted',type=int,nargs='*',default=[1])
    parser.add_argument('--frequency',type=int,default=1)
    parser.add_argument('--samples',type=int,default=4096)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--failure-probability',default='0.05')
    parser.add_argument('--sampling-mode',choices=('random','full_orbit'),default='random')
    parser.add_argument('--full-orbit-cap',type=int,default=4096)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();instance=json.loads(args.instance.read_text());curve,target=read_instance(instance)
    factory=lambda c,a:ResidueSetFeature(c,a,args.residue_order,args.accepted)
    result=recover_with_feature(curve,target,factory,frequency=args.frequency,samples=args.samples,
        seed=args.seed,failure_probability=args.failure_probability,sampling_mode=args.sampling_mode,
        full_orbit_cap=args.full_orbit_cap)
    result.update(curve=instance['curve'],target=target)
    encoded=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(encoded)
    else:print(encoded,end='')
    raise SystemExit(0 if result['status']=='recovered' else 2)


if __name__=='__main__':
    main()
