#!/usr/bin/env python3
"""Recover from a sufficiently strong public Fourier feature, with charged sampling.

No strong feature is assumed to have been constructed. The default coordinate
features can fail calibration. Full-orbit mode is an explicitly linear-cost
diagnostic. Arb enclosures certify phase quantization; every returned relation
also passes exact full-point verification.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from fractions import Fraction
import json
from math import atan2,gcd,isfinite,pi
from pathlib import Path
import random
import time

try:
    from flint import acb,arb,ctx
except ImportError:
    acb=arb=ctx=None

from eds_coordinate_character import division_character
from eds_public_audit import character
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain


@contextmanager
def ball_precision(bits=96):
    if ctx is None:
        raise RuntimeError('python-flint is required for certified phase arithmetic')
    previous=ctx.prec
    ctx.prec=max(previous,bits)
    try:
        yield
    finally:
        ctx.prec=previous


def unit_phase(n,d):
    return acb(arb(2*(n % d))/d).exp_pi_i()


def complex_record(z):
    return dict(real=str(z.real),imag=str(z.imag))


def quantize_phase(z,bins=1024):
    """Choose a bin, then certify error < one bin without an argument branch cut."""
    if type(bins) is not int or bins<16 or bins & (bins-1):
        raise ValueError('bins must be a power of two at least sixteen')
    x,y=float(z.real.mid()),float(z.imag.mid())
    if not isfinite(x) or not isfinite(y) or not abs(z)>0:
        return None
    candidate=int(round(atan2(y,x)*bins/(2*pi))) % bins
    rotated=z*unit_phase(-candidate,bins)
    threshold=(arb(2)*arb.pi()/bins).cos()
    if not rotated.real>abs(z)*threshold:
        return None
    return candidate


def decode_phase_bins(order,frequency,observations,bins=1024):
    """Exact integer reconstruction, conditional on circular errors < 1/8 turn."""
    if type(order) is not int or order<3 or order % 2==0:
        raise ValueError('odd order at least three required')
    if type(frequency) is not int or gcd(frequency,order)!=1:
        raise ValueError('frequency must be invertible modulo the order')
    if type(bins) is not int or bins<16 or bins & (bins-1):
        raise ValueError('bins must be a power of two at least sixteen')
    depth=(order-1).bit_length()
    if len(observations)!=depth+1 or any(type(v) is not int or not 0<=v<bins for v in observations):
        raise ValueError('one valid phase bin is required for each dyadic scale')
    numerator,denominator=observations[-1],bins
    choices=[]
    for observation in reversed(observations[:-1]):
        new_denominator=2*denominator
        candidates=(numerator,numerator+denominator)
        distances=[]
        for value in candidates:
            difference=(value*bins-observation*new_denominator) % (new_denominator*bins)
            distances.append(min(difference,new_denominator*bins-difference))
        if distances[0]==distances[1]:
            return None
        choice=int(distances[1]<distances[0])
        numerator,denominator=candidates[choice],new_denominator
        choices.append(choice)
    residue=((2*numerator*order+denominator)//(2*denominator)) % order
    scalar=residue*pow(frequency,-1,order) % order
    return dict(scalar=scalar,frequency_residue=residue,phase_numerator=numerator,
                phase_denominator=denominator,reverse_choices=choices)


class PublicFeature:
    """Fixed coordinate features; no scalar labels or reference logarithms."""
    def __init__(self,curve,arithmetic,name='ordinate',index=3):
        if name not in ('ordinate','x_threshold','division'):
            raise ValueError('unknown public feature')
        if type(index) is not int:
            raise ValueError('the known division index must be an integer')
        self.curve,self.arithmetic,self.name,self.index=curve,arithmetic,name,index
        self.calls=0

    def __call__(self,point):
        self.calls+=1
        if point is None:
            return 0
        if self.name=='ordinate':
            return character(2*point[1],self.curve.p)
        if self.name=='x_threshold':
            return 1 if 2*point[0]<self.curve.p else -1
        return division_character(self.curve,point,self.index,self.arithmetic)

    def metadata(self):
        return dict(name=self.name,known_index=self.index if self.name=='division' else None,
                    calls=self.calls,labelled_setup_points=0)


def recover_with_feature(curve,target,feature_factory=None,frequency=1,samples=4096,
                         failure_probability='0.05',seed=None,sampling_mode='random',full_orbit_cap=4096):
    """A feature factory receives only (curve, arithmetic), never a target label.

    In random mode, samples are independent uniform scalars in the mathematical
    model. Seeded runs are reproducible experiments; the default uses SystemRandom.
    A failed calibration or phase check returns unknown, without a search fallback.
    """
    if type(frequency) is not int or gcd(frequency,curve.order)!=1:
        raise ValueError('frequency must be invertible modulo the order')
    if type(samples) is not int or samples<1:
        raise ValueError('samples must be a positive integer')
    try:
        delta=Fraction(str(failure_probability))
    except (ValueError,ZeroDivisionError) as exc:
        raise ValueError('failure_probability must be in (0,1)') from exc
    if not 0<delta<1:
        raise ValueError('failure_probability must be in (0,1)')
    if seed is not None and type(seed) is not int:
        raise ValueError('seed must be an integer or None')
    if sampling_mode not in ('random','full_orbit'):
        raise ValueError('sampling_mode must be random or full_orbit')
    if type(full_orbit_cap) is not int or full_orbit_cap<1:
        raise ValueError('full_orbit_cap must be a positive integer')
    started=time.perf_counter()
    arithmetic=Arithmetic(curve)
    with arithmetic.phase('validation'):
        validate_curve_domain(curve,arithmetic)
        if not curve.contains(target) or arithmetic.mul(curve.order,target) is not None:
            raise ValueError('invalid target')
    r=curve.order;frequency%=r;depth=(r-1).bit_length()
    feature=None;phases=[];indices=[];calibration=None;rounding=None;feature_calls=0

    def result(reason,certificate=None):
        return dict(status='recovered' if certificate is not None else 'unknown',reason=reason,
            certificate=certificate,frequency=frequency,sampling_mode=sampling_mode,
            samples_per_mean=len(indices),sample_indices=indices,seed=seed,
            failure_probability=str(delta),calibration=calibration,phases=phases,rounding=rounding,
            phase_bins=1024,dyadic_depth=depth,feature_calls=feature_calls,
            feature=None if feature is None else feature.metadata(),
            group_additions=arithmetic.total_group_additions(),counts=dict(arithmetic.counts),
            seconds=time.perf_counter()-started,
            cost_scope='Validation, feature construction, known-scalar samples, every feature '
                       'evaluation, all target shifts, interval arithmetic, and exact verification '
                       'are charged. Full-orbit mode explicitly enumerates r labelled points. '
                       'No reference logarithm, frequency search, or fallback recovery is used.')

    def certificate_for(k):
        cert=dict(columns=[],U=(-k)%r,V=1,scalar=k,
                  terms=[dict(weight=1,u=(-k)%r,v=1,row=[])])
        with arithmetic.phase('verification'):
            verify_certificate(curve,target,cert,arithmetic)
        return cert

    if target is None:
        return result('identity',certificate_for(0))
    if sampling_mode=='full_orbit' and r>full_orbit_cap:
        return result('full_orbit_limit')
    with ball_precision():
        factory=feature_factory or (lambda c,a:PublicFeature(c,a))
        with arithmetic.phase('feature_setup'):
            feature=factory(curve,arithmetic)
        count=samples if sampling_mode=='random' else r
        rng=random.SystemRandom() if seed is None else random.Random(seed)
        with arithmetic.phase('sample_setup'):
            if sampling_mode=='random':
                indices=[rng.randrange(r) for _ in range(count)]
                points=[arithmetic.mul(j,curve.generator) for j in indices]
            else:
                indices=list(range(r));points=[];P=None
                for _ in indices:
                    points.append(P);P=arithmetic.add(P,curve.generator)
        weights=[unit_phase(-frequency*j,r) for j in indices]

        def estimate(shift):
            nonlocal feature_calls
            total=acb(0)
            with arithmetic.phase('feature_queries'):
                for P,weight in zip(points,weights):
                    T=P if shift is None else arithmetic.add(P,shift)
                    value=feature(T);feature_calls+=1
                    if type(value) is not int or value not in (-1,0,1):
                        raise ValueError('the prototype feature must return an integer in {-1,0,1}')
                    total+=weight*value
            return total/count

        mean=estimate(None)
        # Union bound over the calibration and depth+1 target means. Each
        # complex deviation exceeds epsilon with probability <=4 exp(-N eps^2/4).
        epsilon=(arb(4)*(arb(4*(depth+2)*delta.denominator)/delta.numerator).log()/count).sqrt() if sampling_mode=='random' else arb(0)
        calibrated=abs(mean)>5*epsilon if sampling_mode=='random' else abs(mean)>arb('1e-20')
        calibration=dict(mean=complex_record(mean),magnitude=str(abs(mean)),
                         error_radius=str(epsilon),gate_passed=calibrated)
        if not calibrated:
            return result('weak_calibration')
        current=target
        for i in range(depth+1):
            shifted=estimate(current)
            phase=quantize_phase(shifted*mean.conjugate())
            phases.append(dict(scale=i,target=current,mean=complex_record(shifted),bin=phase))
            if phase is None:
                return result('uncertified_phase')
            with arithmetic.phase('dyadic_targets'):
                current=arithmetic.add(current,current)
        rounding=decode_phase_bins(r,frequency,[row['bin'] for row in phases])
        if rounding is None:
            return result('ambiguous_phase_lift')
        try:
            certificate=certificate_for(rounding['scalar'])
        except ValueError:
            return result('point_verification_failed')
        return result('verified_phase_recovery',certificate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--feature',choices=('ordinate','x_threshold','division'),default='ordinate')
    parser.add_argument('--index',type=int,default=3)
    parser.add_argument('--frequency',type=int,default=1)
    parser.add_argument('--samples',type=int,default=4096)
    parser.add_argument('--failure-probability',default='0.05')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--sampling-mode',choices=('random','full_orbit'),default='random')
    parser.add_argument('--full-orbit-cap',type=int,default=4096)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    curve,target=read_instance(json.loads(args.instance.read_text()))
    factory=lambda c,a:PublicFeature(c,a,args.feature,args.index)
    record=recover_with_feature(curve,target,factory,args.frequency,args.samples,
        args.failure_probability,args.seed,args.sampling_mode,args.full_orbit_cap)
    record.update(curve=asdict(curve),target=target)
    encoded=json.dumps(record,indent=2)+'\n'
    if args.output:args.output.write_text(encoded)
    else:print(encoded,end='')
    return 0 if record['status']=='recovered' else 2


if __name__=='__main__':
    raise SystemExit(main())
