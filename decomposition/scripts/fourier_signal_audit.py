#!/usr/bin/env python3
"""Certified full spectra and conductor bounds, with fully charged orbit scans.

The labelled scans are diagnostics, never frequency advice supplied for free to
the recovery trials. The ray-class proof is in paper.tex; numerical checks do
not establish its universal conclusion. Every feature is zero at the identity.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

from flint import acb,arb,__version__ as flint_version
from eds_public_audit import character
from fourier_phase_oracle import ball_precision,complex_record,recover_with_feature,unit_phase
from frobenius_label_audit import SMALL
from miller_correlation import first_coefficient
from miller_fourier_feature import FEATURES,MillerFeature
from relation_oracle import Arithmetic,Curve,read_instance,verify_certificate
from s3_common import validate_curve_domain
from toy_experiment import mul


SOURCE=('build/sources/kohel-shparlinski-character.pdf',
        'https://www.i2m.univ-amu.fr/perso/david.kohel/pub/character.pdf',
        '645d9022e029055271ae60387518b440075fad282886d8baa9df35f5b55d8d2a')
ANOMALOUS=Curve(7,0,5,7,(3,2))
SMALL_CASES=SMALL+(Curve(19,2,10,17,(3,9)),ANOMALOUS)


def exact_endpoint(value,upper=False):
    q=(value.upper() if upper else value.lower()).fmpq()
    return Fraction(int(q.p),int(q.q))


def outward_grid(value,upper=False,bits=70):
    q=exact_endpoint(value,upper)*2**bits
    n=-(-q.numerator//q.denominator) if upper else q.numerator//q.denominator
    return Fraction(n,2**bits)


def spectrum(values):
    """Unnormalized native Arb DFT, with a certified envelope over a != 0.

    A midpoint chooses one display frequency only. The envelope uses exact
    endpoints of every magnitude; it never assumes that display choice is the
    unique maximum. The 70-bit outward grid permits independent precision replay.
    """
    if len(values)<3:
        raise ValueError('at least three values are required')
    transformed=[z/len(values) for z in acb.dft(values)]
    magnitudes=[abs(z) for z in transformed[1:]]
    best=max(range(len(magnitudes)),key=lambda i:float(magnitudes[i].mid()))+1
    lower=max(outward_grid(z) for z in magnitudes)
    upper=max(outward_grid(z,True) for z in magnitudes)
    return dict(display_frequency=best,display_coefficient=complex_record(transformed[best]),
                display_magnitude=str(abs(transformed[best])),
                maximum_lower=str(max(Fraction(0),lower)),maximum_upper=str(upper),
                frequencies_checked=len(magnitudes),
                dc=complex_record(transformed[0]),dc_magnitude=str(abs(transformed[0])),
                frequency_one=complex_record(transformed[1]))


def conductor_bound(curve,name):
    """Normalized upper bounds, requiring the full prime-order rational group."""
    p,r=curve.p,curve.order
    if name=='ordinate':
        return 4*arb(p).sqrt()/r
    if name=='x_threshold':
        return (arb(1)/p+6*arb(p).sqrt()*(1+arb(p).log()))/r
    if name=='coefficient_threshold' and r!=p:
        return (arb(1)/p+4*arb(p).sqrt()*(1+arb(p).log()))/r
    if name.startswith('coefficient_additive_') and r!=p:
        t=int(name.rsplit('_',1)[1])
        if t % p:
            return 2*arb(p).sqrt()/r
    return None


def feature_vectors(curve,rows,scale,all_additive=False):
    """Build values from saved public coordinates and Miller coefficients."""
    vectors={name:[0] for name in ('ordinate','x_threshold')+FEATURES}
    for row in rows[1:]:
        x,y=row['point'];c=row['coefficient'];v=row['correlation']
        vectors['ordinate'].append(character(2*y,curve.p))
        vectors['x_threshold'].append(1 if 2*x<curve.p else -1)
        vectors['coefficient_character'].append(character(c,curve.p))
        vectors['coefficient_threshold'].append(1 if 2*(scale*c % curve.p)<curve.p else -1)
        vectors['correlation_character'].append(character(v,curve.p))
    parameters=range(1,curve.p) if all_additive else (1,2,3,5,7)
    for t in parameters:
        if not t % curve.p:continue
        vectors['coefficient_additive_'+str(t)]=[acb(0)]+[
            unit_phase(t*scale*row['coefficient'],curve.p) for row in rows[1:]]
    return vectors


def audit_curve(curve,all_additive=False):
    started=time.perf_counter();arithmetic=Arithmetic(curve);kinds=Counter()
    with arithmetic.phase('validation'):
        validate_curve_domain(curve,arithmetic)
    rows=[dict(point=None,coefficient=0,correlation=0)]
    with arithmetic.phase('labelled_diagnostic_scan'):
        point=arithmetic.add(None,curve.generator)
        for _ in range(1,curve.order):
            c,endpoint,steps=first_coefficient(curve,point,curve.order,arithmetic)
            if endpoint is not None:raise AssertionError('Miller endpoint')
            kinds.update(steps);x,y=point
            rows.append(dict(point=point,coefficient=c,
                correlation=(-2*y*c+curve.order*(2*x*x+curve.a)) % curve.p))
            point=arithmetic.add(point,curve.generator)
        if point is not None:raise AssertionError('orbit did not close')
    cG=rows[1]['coefficient'];scale=pow(cG,-1,curve.p) if cG else 1
    results={}
    with ball_precision(128):
        for name,values in feature_vectors(curve,rows,scale,all_additive).items():
            result=spectrum(values);bound=conductor_bound(curve,name)
            scope='all frequencies' if name=='ordinate' or name.startswith(
                'coefficient_additive_') else 'nonzero frequencies'
            if bound is not None:
                upper=Fraction(result['maximum_upper'])
                if not arb(upper.numerator)/upper.denominator < bound:
                    raise AssertionError(('conductor bound failed',curve,name,result,str(bound)))
                if scope=='all frequencies' and not arb(result['dc_magnitude'])<bound:
                    raise AssertionError('DC conductor bound failed')
            result['conductor_bound']=None if bound is None else str(bound)
            result['bound_scope']=None if bound is None else scope
            results[name]=result
    return dict(curve=asdict(curve),coefficient_scale=scale,values=rows,spectra=results,
                labelled_points=len(rows),coefficient_calls=curve.order-1,
                miller_steps=sum(kinds.values()),miller_line_kinds=dict(kinds),
                counts=dict(arithmetic.counts),group_additions=arithmetic.total_group_additions(),
                seconds=time.perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/fourier_signal_audit.json'))
    args=parser.parse_args();fixture=Path('data/interval_norm_instances.json')
    instances=json.loads(fixture.read_text())
    cases=SMALL_CASES+tuple(read_instance(i)[0] for i in instances[:8:2])
    scans=[]
    for curve in cases:
        scans.append(audit_curve(curve,all_additive=curve.order<=43))
        print('certified spectra',curve.p,curve.order,flush=True)
    trials=[];recovered=[]
    for i,instance in enumerate(instances):
        curve,target=read_instance(instance)
        for name in FEATURES:
            result=recover_with_feature(curve,target,lambda c,a,name=name:MillerFeature(c,a,name),
                                        samples=4096,seed=20261207+i)
            if result['status']=='recovered':
                verify_certificate(curve,target,result['certificate'])
            trials.append(dict(curve=asdict(curve),target=target,result=result))
        print('fixed-frequency Miller trials',curve.order,i,flush=True)
    for curve in SMALL_CASES:
        for k in (1,curve.order-2):
            target=mul(k,curve.generator,curve.p,curve.a)
            for name in FEATURES:
                result=recover_with_feature(curve,target,lambda c,a,name=name:MillerFeature(c,a,name),
                                            sampling_mode='full_orbit')
                if result['status']=='recovered':
                    verify_certificate(curve,target,result['certificate'])
                    if result['certificate']['scalar']!=k:raise AssertionError('wrong control scalar')
                recovered.append(dict(curve=asdict(curve),target=target,reference_scalar=k,result=result))
    target=mul(5,ANOMALOUS.generator,ANOMALOUS.p,ANOMALOUS.a)
    result=recover_with_feature(ANOMALOUS,target,MillerFeature,samples=4096,seed=37)
    if result['status']!='recovered' or result['certificate']['scalar']!=5:
        raise AssertionError('anomalous sampled control failed')
    verify_certificate(ANOMALOUS,target,result['certificate'])
    anomaly=dict(curve=asdict(ANOMALOUS),target=target,reference_scalar=5,result=result)
    source_path,url,expected=SOURCE
    actual=hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
    if actual!=expected:raise AssertionError('primary source changed')
    files=('scripts/fourier_signal_audit.py','scripts/miller_fourier_feature.py',
           'scripts/fourier_phase_oracle.py','scripts/miller_correlation.py',str(fixture))
    report=dict(precision_bits=128,envelope_grid_bits=70,python_flint_version=flint_version,
        scope='Full labelled orbit scans and DFTs are charged diagnostics, not free calibration. '
              'Sampled trials use fixed frequency one and no scan results. '
              'Conductor bounds are proved in the paper; finite spectra alone do not prove them. '
              'No bound is claimed for coefficient or centered-correlation quadratic characters.',
        source=dict(path=source_path,url=url,sha256=actual,
                    use='Section 2 Propositions 1-2, Theorem 1 and Lemma 2; '
                        'the conductor-2 Miller ray-class construction is derived in the paper.'),
        files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
        scans=scans,sampled_public=trials,full_orbit_controls=recovered,anomalous_sample=anomaly)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    certificate=dict(curve=asdict(ANOMALOUS),target=target,certificate=result['certificate'])
    Path('data/miller_fourier_certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    Path('data/miller_fourier_instance.json').write_text(json.dumps(
        dict(curve=asdict(ANOMALOUS),target=target),indent=2)+'\n')
    print('written',args.output,'sample statuses',dict(Counter(t['result']['status'] for t in trials)),
          'full-orbit statuses',dict(Counter(t['result']['status'] for t in recovered)),flush=True)


if __name__=='__main__':
    main()
