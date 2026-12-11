#!/usr/bin/env python3
"""Full-normalizer identity checks and certified bounds for all residue maps.

Complete labelled orbits and all residue-indicator spectra are diagnostic work.
The L1 envelope bounds every bounded postprocessing of the d residue labels,
without enumerating 2^d Boolean tables. Public recovery trials use the fixed
predicate residue=1 and frequency one, without diagnostic frequency selection.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from math import gcd
import hashlib
import json
from pathlib import Path
import time

from flint import acb,arb
from eds_public_audit import perfect_value,SOURCE_SHA256
from fourier_phase_oracle import ball_precision,complex_record,recover_with_feature,unit_phase
from fourier_signal_audit import SOURCE,SMALL_CASES,outward_grid
from normalizer_residue import NormalizerResidue,ResidueSetFeature,factor_order,square_multiple
from relation_oracle import Arithmetic,read_instance,verify_certificate
from s3_common import validate_curve_domain
from toy_experiment import mul


def summarize_transform(transform):
    """Certified maximum over nonzero frequencies of an already normalized DFT."""
    maximum=arb(0);best=1;display=-1.0
    for a,z in enumerate(transform[1:],1):
        magnitude=abs(z);maximum=maximum.max(magnitude)
        candidate=float(magnitude.mid())
        if candidate>display:best,display=a,candidate
    return dict(maximum_lower=str(max(Fraction(0),outward_grid(maximum))),
                maximum_upper=str(outward_grid(maximum,True)),display_frequency=best,
                display_coefficient=complex_record(transform[best]),
                dc=complex_record(transform[0]),frequency_one=complex_record(transform[1]),
                nonzero_frequencies=len(transform)-1)


def residue_bounds(p,r,d):
    m=square_multiple(d)
    # Power t has order d/gcd(d,t) and can use its own smaller division index.
    squared_conductors=sum(square_multiple(d//gcd(d,t))**4 for t in range(1,d))
    return m*m*arb(p).sqrt()/r,(1+p*arb(squared_conductors)).sqrt()/r


def residue_roots(p,d):
    factors,_=factor_order(d);exponentiations=0;candidates=0
    for u in range(2,p):
        candidates+=1;root=pow(u,(p-1)//d,p);exponentiations+=1
        primitive=True
        for q in factors:
            exponentiations+=1
            if pow(root,d//q,p)==1:primitive=False;break
        if primitive:
            values=[1]
            for _ in range(1,d):values.append(values[-1]*root%p)
            if len(set(values))!=d:raise AssertionError('root does not have full order')
            return values,dict(candidates=candidates,exponentiations=exponentiations,
                               root_multiplications=d-1,lookup_entries=d)
    raise AssertionError('finite field has no prescribed roots of unity')


def residue_spectra(curve,residues,d):
    r=curve.order;roots,root_cost=residue_roots(curve.p,d)
    lookup={value:j for j,value in enumerate(roots)}
    labels=[-1]+[lookup[v] for v in residues[1:]]
    complex_roots=[unit_phase(j,d) for j in range(d)]
    characters=[];levels=[];envelope=[arb(0) for _ in range(r)]
    for t in range(1,d):
        values=[acb(0)]+[complex_roots[t*j%d] for j in labels[1:]]
        transformed=[z/r for z in acb.dft(values)];record=summarize_transform(transformed)
        order=d//gcd(d,t);bound,_=residue_bounds(curve.p,r,order)
        if not all(abs(z)<bound for z in transformed):
            raise AssertionError('normalizer character conductor bound failed')
        record.update(power=t,character_order=order,conductor_degree=square_multiple(order)**2,
                      conductor_bound=str(bound))
        characters.append(record)
    for j in range(d):
        indicator=[int(label==j) for label in labels]
        transformed=[z/r for z in acb.dft(indicator)]
        for a,z in enumerate(transformed[1:],1):envelope[a]+=abs(z)
        sign_transform=[2*transformed[0]-arb(r-1)/r]+[2*z+arb(1)/r for z in transformed[1:]]
        levels.append(dict(label=j,residue=roots[j],count=sum(indicator),
                           indicator=summarize_transform(transformed),
                           one_vs_rest=summarize_transform(sign_transform)))
    maximum=arb(0)
    for value in envelope[1:]:maximum=maximum.max(value)
    _,bound=residue_bounds(curve.p,r,d)
    if not maximum<bound:raise AssertionError('all-label-map conductor bound failed')
    return dict(roots=roots,root_setup=root_cost,labels=labels,characters=characters,levels=levels,
                all_bounded_maps_upper=str(outward_grid(maximum,True)),
                all_bounded_maps_conductor_bound=str(bound),
                envelope_definition='max over a!=0 of sum over labels of abs(DFT(indicator)/r)',
                dft_count=2*d-1,nonzero_coefficients_checked=(2*d-1)*(r-1))


def audit_curve(curve,max_order=13):
    started=time.perf_counter();arithmetic=Arithmetic(curve);r=curve.order
    with arithmetic.phase('validation'):validate_curve_domain(curve,arithmetic)
    if gcd(r,curve.p-1)!=1:raise ValueError('the normalizer is not defined in this domain')
    points=[];P=None
    with arithmetic.phase('labelled_diagnostic_scan'):
        for _ in range(r):points.append(P);P=arithmetic.add(P,curve.generator)
    if P is not None or len(set(points))!=r:raise AssertionError('orbit failed')
    reference=[0]+[perfect_value(curve,P) for P in points[1:]]
    records=[]
    with ball_precision(128):
        for d in range(2,max_order+1):
            if (curve.p-1)%d:continue
            with arithmetic.phase('residue_evaluation'):
                evaluator=NormalizerResidue(curve,arithmetic,d)
                residues=[evaluator(P) for P in points]
            expected=[pow(value,(curve.p-1)//d,curve.p) for value in reference]
            if residues!=expected:raise AssertionError('known-division residue differs from full normalizer')
            records.append(dict(order=d,residues=residues,evaluator=evaluator.metadata(),
                                spectra=residue_spectra(curve,residues,d)))
    return dict(curve=asdict(curve),points=points,normalizer_values=reference,residue_orders=records,
                labelled_points=r,full_normalizer_reference_calls=r-1,
                finite_residue_identities=(r-1)*len(records),group_additions=arithmetic.total_group_additions(),
                counts=dict(arithmetic.counts),seconds=time.perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/normalizer_residue_audit.json'))
    parser.add_argument('--max-residue-order',type=int,default=13)
    args=parser.parse_args()
    if not 2<=args.max_residue_order<=128:raise ValueError('diagnostic residue-order cap must be 2..128')
    fixture=Path('data/interval_norm_instances.json');instances=json.loads(fixture.read_text())
    curves=SMALL_CASES+tuple(read_instance(row)[0] for row in instances[:8:2])
    scans=[]
    for curve in curves:
        scans.append(audit_curve(curve,args.max_residue_order))
        print('complete residue identities and spectra',curve.order,flush=True)
    trials=[]
    for i,instance in enumerate(instances):
        curve,target=read_instance(instance)
        for d in range(2,args.max_residue_order+1):
            if (curve.p-1)%d:continue
            factory=lambda c,a,d=d:ResidueSetFeature(c,a,d)
            result=recover_with_feature(curve,target,factory,samples=4096,seed=20261207+i)
            if result['status']=='recovered':verify_certificate(curve,target,result['certificate'])
            trials.append(dict(curve=asdict(curve),target=target,result=result))
        print('fixed residue=1 public trials',curve.order,i,flush=True)
    controls=[];example=None
    for scan in scans[:5]:
        curve,_=read_instance(dict(curve=scan['curve'],target=scan['curve']['generator']))
        for record in scan['residue_orders']:
            d=record['order'];target=mul(curve.order-2,curve.generator,curve.p,curve.a)
            result=recover_with_feature(curve,target,lambda c,a,d=d:ResidueSetFeature(c,a,d),
                                        sampling_mode='full_orbit')
            if result['status']=='recovered':
                verify_certificate(curve,target,result['certificate'])
                if result['certificate']['scalar']!=curve.order-2:raise AssertionError('wrong control scalar')
            controls.append(dict(curve=asdict(curve),target=target,result=result))
    # Fixed curve, residue order, accepted value, and frequency before sampling.
    curve=SMALL_CASES[1];target=mul(17,curve.generator,curve.p,curve.a)
    result=recover_with_feature(curve,target,lambda c,a:ResidueSetFeature(c,a,3),
                                samples=131072,seed=37)
    if result['status']!='recovered' or result['certificate']['scalar']!=17:
        raise AssertionError('small sampled cubic-residue control failed')
    verify_certificate(curve,target,result['certificate'])
    sample=dict(curve=asdict(curve),target=target,result=result)
    sources=[]
    for path,url,digest in (SOURCE,('build/sources/lauter-stange-0803.0728.pdf',
                                'https://arxiv.org/pdf/0803.0728v2',SOURCE_SHA256)):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise AssertionError('source changed')
        sources.append(dict(path=path,url=url,sha256=digest))
    paths=('scripts/normalizer_residue.py','scripts/audit_normalizer_residue.py',
           'scripts/eds_public_audit.py','scripts/fourier_phase_oracle.py',str(fixture))
    report=dict(precision_bits=128,max_residue_order=args.max_residue_order,sources=sources,
        files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        scope='The complete labelled orbits, full-normalizer reference values, root tables and '
              'spectral envelopes are charged diagnostics. Public trials use only the fixed '
              'predicate residue=1 at frequency one. The envelope covers every bounded function '
              'of the tested residue labels, not just the displayed single-class predicates. '
              'The symbolic theorem applies when gcd(r,p-1)=1; it does not supply a strong signal.',
        scans=scans,sampled_public=trials,full_orbit_controls=controls,sampled_control=sample)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    example=dict(result,curve=asdict(curve),target=target)
    Path('data/normalizer_residue_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
    Path('data/normalizer_residue_instance.json').write_text(json.dumps(
        {key:example[key] for key in ('curve','target')},indent=2)+'\n')
    print('written',args.output,'public statuses',dict(Counter(t['result']['status'] for t in trials)),
          'full-orbit statuses',dict(Counter(t['result']['status'] for t in controls)),flush=True)


if __name__=='__main__':
    main()
