#!/usr/bin/env python3
"""Public Miller features for the existing, conditional phase-recovery backend.

Feature setup uses only the curve and its generator. It never enumerates labels.
The coefficient and centered-correlation characters have no general strong-signal
guarantee. The coefficient threshold has a small all-frequency upper bound away
from anomalous curves. Every failed calibration returns unknown.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from eds_public_audit import character
from fourier_phase_oracle import recover_with_feature
from miller_correlation import first_coefficient
from relation_oracle import read_instance


FEATURES=('coefficient_character','coefficient_threshold','correlation_character')


class MillerFeature:
    """Internal evaluator on an already validated prime-order curve and points."""
    def __init__(self,curve,arithmetic,name='coefficient_threshold'):
        if name not in FEATURES:
            raise ValueError('unknown Miller feature')
        self.curve,self.arithmetic,self.name=curve,arithmetic,name
        self.calls=self.coefficient_calls=0
        self.kinds=Counter()
        self.generator_coefficient=None
        self.scale=1
        if name=='coefficient_threshold':
            self.generator_coefficient=self.coefficient(curve.generator)
            if self.generator_coefficient:
                self.scale=pow(self.generator_coefficient,-1,curve.p)

    def coefficient(self,point):
        self.coefficient_calls+=1
        c,endpoint,kinds=first_coefficient(self.curve,point,self.curve.order,self.arithmetic)
        if endpoint is not None:
            raise ValueError('Miller feature point is outside the prescribed subgroup')
        self.kinds.update(kinds)
        return c

    def __call__(self,point):
        self.calls+=1
        if point is None:
            return 0
        c=self.coefficient(point)
        if self.name=='coefficient_character':
            return character(c,self.curve.p)
        if self.name=='coefficient_threshold':
            return 1 if 2*(self.scale*c % self.curve.p)<self.curve.p else -1
        x,y=point
        return character((-2*y*c+self.curve.order*(2*x*x+self.curve.a)) % self.curve.p,
                         self.curve.p)

    def metadata(self):
        return dict(name=self.name,calls=self.calls,coefficient_calls=self.coefficient_calls,
                    labelled_setup_points=0,generator_coefficient=self.generator_coefficient,
                    coefficient_scale=self.scale,miller_steps=sum(self.kinds.values()),
                    miller_line_kinds=dict(self.kinds),
                    miller_inversions=self.kinds['tangent']+self.kinds['secant'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--feature',choices=FEATURES,default='coefficient_threshold')
    parser.add_argument('--frequency',type=int,default=1)
    parser.add_argument('--samples',type=int,default=4096)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--failure-probability',default='0.05')
    parser.add_argument('--sampling-mode',choices=('random','full_orbit'),default='random')
    parser.add_argument('--full-orbit-cap',type=int,default=4096)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    instance=json.loads(args.instance.read_text())
    curve,target=read_instance(instance)
    result=recover_with_feature(curve,target,lambda c,a:MillerFeature(c,a,args.feature),
        frequency=args.frequency,samples=args.samples,seed=args.seed,
        failure_probability=args.failure_probability,sampling_mode=args.sampling_mode,
        full_orbit_cap=args.full_orbit_cap)
    result.update(curve=instance['curve'],target=target)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status']=='recovered' else 2)


if __name__=='__main__':
    main()
