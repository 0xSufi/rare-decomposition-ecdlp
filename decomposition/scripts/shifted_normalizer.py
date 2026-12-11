#!/usr/bin/env python3
"""Public quadratic characters of affine transforms of the full EDS normalizer.

The feature is chi(Phi(P)/Phi(G) + t), with value zero at O. Setup and
evaluation use only known division indices. No strong Fourier signal is
assumed; the existing phase backend returns unknown on failed calibration.
"""

import argparse
import json
from math import gcd
from pathlib import Path

from eds_public_audit import DivisionValues,character
from fourier_phase_oracle import recover_with_feature
from relation_oracle import read_instance


class ShiftedNormalizerFeature:
    """Point evaluator on an already validated prime-order rational group."""
    def __init__(self,curve,arithmetic,offset=1):
        if type(offset) is not int:
            raise ValueError('the field offset must be an integer')
        if curve.order<5 or gcd(curve.order,curve.p-1)!=1:
            raise ValueError('the normalizer requires r >= 5 and gcd(r,p-1)=1')
        self.curve=curve
        self.offset=offset % curve.p
        self.exponent=pow(curve.order**2,-1,curve.p-1)
        self.calls=self.normalizer_calls=self.division_steps=self.character_calls=0
        self.base=self.normalizer(curve.generator)
        self.scale=pow(self.base,-1,curve.p)

    def normalizer(self,point):
        if point is None:return 0
        values=DivisionValues(self.curve,point)
        numerator=values.value(self.curve.p-1)
        denominator=values.value(self.curve.p-1+self.curve.order)
        if not numerator or not denominator:
            raise ValueError('point does not satisfy the normalization domain')
        self.normalizer_calls+=1
        self.division_steps+=values.steps
        return pow(numerator*pow(denominator,-1,self.curve.p) % self.curve.p,
                   self.exponent,self.curve.p)

    def __call__(self,point):
        self.calls+=1
        if point is None:return 0
        value=self.normalizer(point)
        self.character_calls+=1
        return character(self.scale*value+self.offset,self.curve.p)

    def metadata(self):
        return dict(name='shifted_full_normalizer',offset=self.offset,calls=self.calls,
                    generator_normalizer=self.base,normalizer_scale=self.scale,
                    normalizer_exponent=self.exponent,
                    known_division_indices=[self.curve.p-1,self.curve.p-1+self.curve.order],
                    normalizer_calls=self.normalizer_calls,
                    setup_normalizer_calls=1,division_recurrence_steps=self.division_steps,
                    normalizer_exponentiations=self.normalizer_calls,
                    character_calls=self.character_calls,
                    field_inversions=1+2*self.normalizer_calls,exponent_inversions=1,
                    labelled_setup_points=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--offset',type=int,default=1)
    parser.add_argument('--frequency',type=int,default=1)
    parser.add_argument('--samples',type=int,default=4096)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--failure-probability',default='0.05')
    parser.add_argument('--sampling-mode',choices=('random','full_orbit'),default='random')
    parser.add_argument('--full-orbit-cap',type=int,default=4096)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    instance=json.loads(args.instance.read_text());curve,target=read_instance(instance)
    result=recover_with_feature(curve,target,
        lambda c,a:ShiftedNormalizerFeature(c,a,args.offset),frequency=args.frequency,
        samples=args.samples,seed=args.seed,failure_probability=args.failure_probability,
        sampling_mode=args.sampling_mode,full_orbit_cap=args.full_orbit_cap)
    result.update(curve=instance['curve'],target=target)
    encoded=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(encoded)
    else:print(encoded,end='')
    raise SystemExit(0 if result['status']=='recovered' else 2)


if __name__=='__main__':
    main()
