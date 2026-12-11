#!/usr/bin/env python3
"""Exhaust all known-index quadratic division characters on capped toy curves.

Odd indices are products of two dilated ordinate characters; even indices
permute the ordinate spectrum. The scan enumerates labels and is charged as
diagnostic work. Recovery after selection is a correctness control, not a cheap
oracle. This module never changes the original Fourier recovery backend.
"""

import argparse
from dataclasses import asdict
from fractions import Fraction
from math import gcd
import hashlib
import json
from pathlib import Path
import time

from flint import arb
from eds_public_audit import character
from fourier_phase_oracle import PublicFeature,ball_precision,recover_with_feature
from fourier_signal_audit import SOURCE,exact_endpoint,spectrum
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain


def dilation_classes(order):
    """Orbits of n -> -n and n -> 1/n, including the constant n=+/-1 class."""
    if type(order) is not int or order<5 or order%2==0:
        raise ValueError('an odd prime order at least five is required')
    seen=set();classes=[]
    for n in range(1,order):
        if n in seen:continue
        inverse=pow(n,-1,order)
        orbit=sorted({n,(-n)%order,inverse,(-inverse)%order})
        classes.append(orbit);seen.update(orbit)
    if len(seen)!=order-1:raise AssertionError('incomplete multiplier coverage')
    return classes


def short_fraction(n,order):
    """Gauss-reduce the lattice a = n*b mod order using exact integer arithmetic."""
    if type(n) is not int or type(order) is not int or order<3 or gcd(n,order)!=1:
        raise ValueError('a unit multiplier and modulus at least three are required')
    u=(order,0);v=(n%order,1)
    norm=lambda x:x[0]*x[0]+x[1]*x[1]
    steps=0
    while True:
        if norm(v)<norm(u):u,v=v,u
        dot=u[0]*v[0]+u[1]*v[1]
        q=(2*dot+norm(u))//(2*norm(u))
        if not q:break
        v=(v[0]-q*u[0],v[1]-q*u[1]);steps+=1
    if u[1]<0:u=(-u[0],-u[1])
    if (u[0]-n*u[1])%order or not u[0] or not u[1]:
        raise ValueError('no usable nonzero numerator and denominator')
    return dict(numerator=u[0],denominator=u[1],squared_norm=norm(u),
                gcd=gcd(*u),reduction_steps=steps)


def pullback_bound(p,order,a,b):
    """Conductor bound after a common invertible change of group parameter.

    The ramification support is E[2a] symmetric-difference E[2b]. Removing O,
    where the normalized local character is nonzero, contributes the extra 1.
    The constant case is stated only at nonzero group frequencies.
    """
    if not a or not b or gcd(a*b,p*order)!=1:
        raise ValueError('multipliers must be nonzero, separable and units modulo the order')
    d=gcd(a,b);conductor=4*(a*a+b*b-2*d*d)
    if not conductor:
        return conductor,arb(1)/order
    return conductor,(conductor*arb(p).sqrt()+1)/order


def gate_sample_floor(order,upper,failure_probability=Fraction(1,20)):
    """Necessary N on the simultaneous concentration event, using a spectral cap."""
    upper=Fraction(upper);delta=Fraction(failure_probability)
    if upper<=0 or not 0<delta<1:raise ValueError('positive cap and failure probability in (0,1) required')
    depth=(order-1).bit_length()
    threshold=64*(arb(4*(depth+2)*delta.denominator)/delta.numerator).log()
    threshold*=arb(upper.denominator)**2/arb(upper.numerator)**2
    lower=exact_endpoint(threshold)
    return lower.numerator//lower.denominator+1


def audit_curve(curve,order_cap=8011):
    if curve.order>order_cap:raise ValueError('complete-spectrum diagnostic order cap exceeded')
    started=time.perf_counter();arithmetic=Arithmetic(curve)
    with arithmetic.phase('validation'):validate_curve_domain(curve,arithmetic)
    r=curve.order;points=[];g=[];P=None
    with arithmetic.phase('labelled_diagnostic_scan'):
        for _ in range(r):
            points.append(P);g.append(0 if P is None else character(2*P[1],curve.p))
            P=arithmetic.add(P,curve.generator)
    if P is not None or len(set(points))!=r:raise AssertionError('invalid orbit')
    rows=[]
    with ball_precision(128):
        base=spectrum(g)
        for orbit in dilation_classes(r):
            n=orbit[0];values=[g[j]*g[n*j%r] for j in range(r)]
            result=spectrum(values);fraction=short_fraction(n,r)
            a,b=fraction['numerator'],fraction['denominator']
            conductor,bound=pullback_bound(curve.p,r,a,b)
            cap=Fraction(result['maximum_upper'])
            # The constant case has the exact cap 1/r, so interval rounding may
            # straddle equality. For ramified cases the toy bounds have slack.
            if conductor and not arb(cap.numerator)/cap.denominator<bound:
                raise AssertionError('pullback conductor bound failed')
            if not conductor:
                if not Fraction(result['maximum_lower'])<=Fraction(1,r)<=cap:
                    raise AssertionError('constant feature spectrum failed')
            rows.append(dict(multiplier=n,equivalent_multipliers=orbit,
                             short_fraction=fraction,conductor_degree=conductor,
                             conductor_bound=str(bound),spectrum=result))
        best=max(rows,key=lambda row:Fraction(row['spectrum']['maximum_lower']))
        lower=max(Fraction(row['spectrum']['maximum_lower']) for row in rows)
        upper=max(Fraction(row['spectrum']['maximum_upper']) for row in rows)
        family_upper=max(upper,Fraction(base['maximum_upper']))
        n=best['multiplier'];index=n if n%2 else n+r
        frequency=best['spectrum']['display_frequency']*pow(2,-1,r)%r
        minimum_samples=gate_sample_floor(r,family_upper)
    return dict(curve=asdict(curve),points=points,ordinate_values=g,base_spectrum=base,
        classes=rows,covered_nonzero_multipliers=sum(len(row['equivalent_multipliers']) for row in rows),
        odd_family_maximum_lower=str(lower),odd_family_maximum_upper=str(upper),
        all_known_indices_maximum_upper=str(family_upper),
        calibration_necessary_samples=minimum_samples,calibration_failure_probability='1/20',
        selected=dict(multiplier=n,known_odd_index=index,frequency=frequency,
                      selection='largest certified lower bound; uniqueness is not asserted'),
        labelled_points=r,ordinate_character_evaluations=r-1,
        pointwise_product_entries=r*len(rows),dft_count=1+len(rows),
        nonzero_coefficients_checked=(r-1)*(1+len(rows)),
        group_additions=arithmetic.total_group_additions(),counts=dict(arithmetic.counts),
        seconds=time.perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/division_spectrum_audit.json'))
    parser.add_argument('--order-cap',type=int,default=8011)
    args=parser.parse_args();fixture=Path('data/interval_norm_instances.json')
    instances=json.loads(fixture.read_text());scans=[];controls=[];example=None
    for offset in range(0,len(instances),2):
        curve,_=read_instance(instances[offset])
        if curve.order>args.order_cap:continue
        scan=audit_curve(curve,args.order_cap);scans.append(scan)
        selected=scan['selected'];index=selected['known_odd_index'];frequency=selected['frequency']
        print('complete known-index spectrum',curve.order,'classes',len(scan['classes']),
              'maximum',float(Fraction(scan['all_known_indices_maximum_upper'])),flush=True)
        for instance in instances[offset:offset+2]:
            _,target=read_instance(instance)
            factory=lambda c,a,index=index:PublicFeature(c,a,'division',index)
            result=recover_with_feature(curve,target,factory,frequency=frequency,
                                        sampling_mode='full_orbit',full_orbit_cap=args.order_cap)
            if result['status']!='recovered':raise AssertionError('selected full-orbit recovery failed')
            verify_certificate(curve,target,result['certificate'])
            controls.append(dict(curve=asdict(curve),target=target,result=result,
                selection_scan_index=len(scans)-1,
                full_cost_group_additions=scan['group_additions']+result['group_additions'],
                full_cost_seconds=scan['seconds']+result['seconds'],
                scope='Includes the complete labelled feature/frequency search before this query; '
                      'DFT and product counts are in the referenced scan. No free frequency discovery.'))
            example=dict(result,curve=asdict(curve),target=target)
    if not scans:raise ValueError('no public curve falls within the diagnostic order cap')
    source_path,url,expected=SOURCE
    if hashlib.sha256(Path(source_path).read_bytes()).hexdigest()!=expected:
        raise AssertionError('primary source changed')
    paths=('scripts/division_spectrum_audit.py','scripts/fourier_signal_audit.py',
           'scripts/fourier_phase_oracle.py','scripts/eds_coordinate_character.py',str(fixture))
    report=dict(precision_bits=128,scope='All known-index quadratic division characters are '
        'covered modulo 2r on the listed curves. The exhaustive labelled diagnostic and selected '
        'full-orbit recoveries do not give below-square-root total work. The conductor argument '
        'is a symbolic bound for each separable integer pair, not a universal strong-signal exclusion '
        'for arbitrary large multipliers.',
        source=dict(path=source_path,url=url,sha256=expected,
                    use='Ramified character conductor and inverse-root estimates; '
                        'the dilation pullback calculation is derived in the paper.'),
        files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        scans=scans,selected_full_orbit_controls=controls)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    Path('data/division_spectrum_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    Path('data/division_spectrum_instance.json').write_text(json.dumps(
        {k:example[k] for k in ('curve','target')},indent=2)+'\n')
    print('written',args.output,'verified controls',len(controls),flush=True)


if __name__=='__main__':
    main()
