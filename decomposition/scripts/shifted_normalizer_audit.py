#!/usr/bin/env python3
"""Exact sixth-moment bounds for every affine quadratic normalizer character.

Full labelled scans and cyclic integer convolutions are charged diagnostics.
Negating the field offset only reflects the group sequence up to a sign, so
one representative from each {t,-t} covers the whole field. Moments certify
all nonzero frequencies without computing their individual complex values.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

from flint import fmpz,fmpz_poly,__version__ as flint_version
from division_spectrum_audit import gate_sample_floor
from eds_public_audit import DivisionValues,SOURCE_SHA256,character
from fourier_phase_oracle import ball_precision,recover_with_feature
from fourier_signal_audit import SMALL_CASES,spectrum
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain
from shifted_normalizer import ShiftedNormalizerFeature


def cyclic_moment(values,power=3):
    """Exact sum of all unnormalized nonzero |DFT|^(2*power), divided by two.

    For an odd-length real integer vector, conjugate frequencies have equal
    magnitude. Thus this integer bounds each nonzero coefficient to the
    power 2*power. The DC contribution is removed before division by two.
    """
    r=len(values)
    if r<3 or r%2==0 or any(type(v) is not int for v in values):
        raise ValueError('an odd-length integer vector of length at least three is required')
    if type(power) is not int or power<1:
        raise ValueError('a positive integer convolution power is required')
    modulus=fmpz_poly([-1]+[0]*(r-1)+[1])
    convolution=(fmpz_poly(values)**power)%modulus
    energy=sum(int(v)**2 for v in convolution)
    dc=sum(values)
    total=r*energy-dc**(2*power)
    if total<0 or total%2:
        raise AssertionError('invalid exact nonzero spectral moment')
    return dict(order=r,power=power,dc=dc,convolution_energy=energy,
                conjugate_pair_budget=total//2)


def moment_upper(moment,bits=70):
    """Outward rational bound using an exact integer root, no float rounding."""
    if type(bits) is not int or bits<1:
        raise ValueError('a positive integer precision is required')
    degree=2*moment['power'];budget=moment['conjugate_pair_budget']
    shifted=budget << (bits*degree)
    root=int(fmpz(shifted).root(degree))
    root+=int(root**degree!=shifted)
    return Fraction(root,moment['order']*(1<<bits))


def shifted_values(normalized,p,offset,characters=None):
    """O is forced to zero, even when chi(offset) is nonzero."""
    if characters is None:characters=[character(j,p) for j in range(p)]
    return [0]+[characters[(value+offset)%p] for value in normalized[1:]]


def audit_curve(curve,order_cap=32707,progress=False):
    if curve.order>order_cap:
        raise ValueError('complete moment diagnostic order cap exceeded')
    started=time.perf_counter();arithmetic=Arithmetic(curve)
    with arithmetic.phase('validation'):validate_curve_domain(curve,arithmetic)
    evaluator=ShiftedNormalizerFeature(curve,arithmetic)
    r,p=curve.order,curve.p
    points=[];normalized=[];point=None
    with arithmetic.phase('labelled_diagnostic_scan'):
        for _ in range(r):
            points.append(point)
            normalized.append(evaluator.scale*evaluator.normalizer(point)%p)
            point=arithmetic.add(point,curve.generator)
    if point is not None or len(set(points))!=r:
        raise AssertionError('invalid labelled orbit')
    # Independent composition replay: one recurrence at the known generator,
    # instead of the two large known-index recurrences at each orbit point.
    reference=DivisionValues(curve,curve.generator)
    for j,value in enumerate(normalized):
        expected=0 if not j else pow(evaluator.base,j*j-1,p)*reference.value(j)%p
        if value!=expected or normalized[-j%r]!=-value%p:
            raise AssertionError('normalizer composition or oddness failed')
    characters=[character(j,p) for j in range(p)]
    setup_seconds=time.perf_counter()-started;rows=[];best=None
    for offset in range((p+1)//2):
        values=shifted_values(normalized,p,offset,characters)
        moment=cyclic_moment(values)
        row=dict(offset=offset,zeros=values.count(0),moment=moment)
        rows.append(row)
        if best is None or moment['conjugate_pair_budget']>best['moment']['conjugate_pair_budget']:
            best=row
        if progress and offset and offset%1024==0:
            print('moment progress',r,offset+1,'/',(p+1)//2,flush=True)
    upper=moment_upper(best['moment'])
    # One certified spectrum supplies a recovery candidate, not the maximum
    # over all shifts. The global upper bound comes from every exact moment.
    with ball_precision(128):
        selected_spectrum=spectrum(shifted_values(normalized,p,best['offset'],characters))
        if Fraction(selected_spectrum['maximum_lower'])>upper:
            raise AssertionError('selected spectrum exceeds moment bound')
        sample_floor=gate_sample_floor(r,upper)
    return dict(curve=asdict(curve),points=points,normalized_values=normalized,
        generator_normalizer=evaluator.base,offsets=rows,
        covered_field_offsets=p,representative_offsets=len(rows),
        all_affine_characters_nonzero_upper=str(upper),
        calibration_necessary_samples=sample_floor,calibration_failure_probability='1/20',
        selected=dict(offset=best['offset'],frequency=selected_spectrum['display_frequency'],
            spectrum=selected_spectrum,
            rule='Largest exact sixth moment, then one certified DFT; not a global maximum claim'),
        evaluator=evaluator.metadata(),labelled_points=r,composition_checks=r-1,
        oddness_checks=r,reference_division_steps=reference.steps,
        character_table_evaluations=p,feature_vector_entries=r*len(rows),
        cyclic_integer_cubes=len(rows),maximum_cyclic_coefficients=r,
        certified_offset_frequency_pairs=p*(r-1),certified_dfts=1,
        group_additions=arithmetic.total_group_additions(),counts=dict(arithmetic.counts),
        setup_seconds=setup_seconds,seconds=time.perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/shifted_normalizer_audit.json'))
    parser.add_argument('--order-cap',type=int,default=32707)
    parser.add_argument('--control-order-cap',type=int,default=8011)
    args=parser.parse_args()
    if args.order_cap<43 or args.control_order_cap<1:
        raise ValueError('scan cap must be at least 43 and control cap positive')
    fixture=Path('data/interval_norm_instances.json');instances=json.loads(fixture.read_text())
    curves=SMALL_CASES+tuple(read_instance(row)[0] for row in instances[::2]
                           if row['curve']['order']<=args.order_cap)
    scans=[]
    for curve in curves:
        scan=audit_curve(curve,args.order_cap,True);scans.append(scan)
        # Checkpoint each finished curve independently of subsequent trials.
        checkpoint=Path('build/shifted-normalizer')/(str(curve.p)+'_'+str(curve.order)+'.json')
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        checkpoint.write_text(json.dumps(scan,indent=2)+'\n')
        print('complete shifted normalizer',curve.order,'offsets',scan['covered_field_offsets'],
              'upper',float(Fraction(scan['all_affine_characters_nonzero_upper'])),flush=True)
    sampled=[]
    for i,instance in enumerate(instances):
        curve,target=read_instance(instance)
        result=recover_with_feature(curve,target,ShiftedNormalizerFeature,samples=4096,seed=20261208+i)
        if result['status']=='recovered':verify_certificate(curve,target,result['certificate'])
        sampled.append(dict(curve=asdict(curve),target=target,result=result))
        print('fixed offset-one public trial',curve.order,result['status'],flush=True)
    controls=[];example=None;example_parameters=None
    for scan_index,scan in enumerate(scans):
        if scan['curve']['order']>args.control_order_cap:continue
        matching=[row for row in instances if asdict(read_instance(row)[0])==scan['curve']]
        if not matching:continue
        selected=scan['selected']
        for instance in matching:
            curve,target=read_instance(instance)
            result=recover_with_feature(curve,target,
                lambda c,a:ShiftedNormalizerFeature(c,a,selected['offset']),
                frequency=selected['frequency'],sampling_mode='full_orbit',
                full_orbit_cap=args.control_order_cap)
            if result['status']!='recovered':raise AssertionError('selected full-orbit recovery failed')
            verify_certificate(curve,target,result['certificate'])
            controls.append(dict(curve=asdict(curve),target=target,result=result,
                selection_scan_index=scan_index,
                full_cost_seconds=scan['seconds']+result['seconds'],
                full_cost_group_additions=scan['group_additions']+result['group_additions'],
                scope='Full cost includes the preceding exhaustive labelled moment scan; '
                      'integer polynomial and field-work counts are in that scan.'))
            example=dict(result,curve=asdict(curve),target=target)
            example_parameters=selected
            print('selected full-orbit recovery',curve.order,'verified',flush=True)
    source=Path('build/sources/lauter-stange-0803.0728.pdf')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('pinned normalizer source changed')
    paths=('scripts/shifted_normalizer.py','scripts/shifted_normalizer_audit.py',
           'scripts/eds_public_audit.py','scripts/fourier_phase_oracle.py',
           'scripts/division_spectrum_audit.py','scripts/fourier_signal_audit.py',str(fixture))
    report=dict(flint_version=flint_version,precision_bits=128,moment_root_grid_bits=70,
        source=dict(path=str(source),url='https://arxiv.org/pdf/0803.0728v2',sha256=SOURCE_SHA256,
                    use='Public EDS normalizer; raw composition normalization is checked separately.'),
        files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        scope='Exact finite bounds cover every chi(a*Phi(P)+b), a!=0, on the listed '
              'curves, with zero at O. They do not prove a uniform asymptotic bound. '
              'Labelled scans and moment computations are charged diagnostics. Fixed '
              'public trials use offset and frequency one without scan data. Selected '
              'full-orbit controls include the entire selection scan in their total costs.',
        scans=scans,sampled_public=sampled,selected_full_orbit_controls=controls)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if example is not None:
        Path('data/shifted_normalizer_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
        public={k:example[k] for k in ('curve','target')}
        public['feature_parameters']={k:example_parameters[k] for k in ('offset','frequency')}
        Path('data/shifted_normalizer_instance.json').write_text(json.dumps(public,indent=2)+'\n')
    print('written',args.output,'public statuses',dict(Counter(x['result']['status'] for x in sampled)),
          'verified controls',len(controls),flush=True)


if __name__=='__main__':
    main()
