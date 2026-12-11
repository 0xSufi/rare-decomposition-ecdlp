#!/usr/bin/env python3
"""Phase-recovery controls, fixed public features, and fully charged orbits."""

import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random

from fourier_phase_oracle import PublicFeature,decode_phase_bins,recover_with_feature
from frobenius_label_audit import SMALL
from relation_oracle import Curve,bsgs,read_instance,verify_certificate
from toy_experiment import mul


SOURCES=(
 ('build/sources/akavia-goldwasser-safra-2003.pdf',
  'https://people.csail.mit.edu/akavia/2003-focsAGS.pdf',
  '02df7e48d11a3b376bd1710b6da40a27bab906f76cbf21d12c36473169476a18',
  'Theorem 5 and Section 1.1.3; Fourier learning is context, not implemented frequency discovery.'),
 ('build/sources/hoeffding-1963.pdf',
  'https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf',
  '3021bcc097ef23a99a84d0eef8dcce2fd835c71df79a105727d3e03f8f0b8930',
  'Theorem 2, printed page 16; coordinatewise bounded-variable concentration.'))


class LabelledParityControl:
    """A deliberately expensive strong signal, never exposed by the public CLI."""
    def __init__(self,curve,arithmetic):
        self.curve,self.calls=curve,0
        rng=random.Random(20261207+curve.order)
        self.flips=set(rng.sample(range(curve.order),curve.order//10))
        self.values={};point=None
        for j in range(curve.order):
            self.values[point]=(-1 if j % 2 else 1)*(-1 if j in self.flips else 1)
            point=arithmetic.add(point,curve.generator)
        if point is not None or len(self.values)!=curve.order:
            raise AssertionError('invalid labelled control orbit')

    def __call__(self,point):
        self.calls+=1
        return self.values[point]

    def metadata(self):
        return dict(name='labelled_noisy_parity_control',calls=self.calls,
                    labelled_setup_points=self.curve.order,lookup_entries=len(self.values),
                    flipped_labels=sorted(self.flips),
                    scope='All r labelled points are enumerated and stored during charged setup. '
                          'This control is not a cheap feature construction.')


def decoder_controls():
    rng=random.Random(20261207)
    results=[]
    for r in (7,19,43,541,2**256-189,2**521-1):
        labels=[0,1,r//2,r-1]+[rng.randrange(r) for _ in range(12)]
        for k in labels:
            observations=[];errors=[]
            for i in range((r-1).bit_length()+1):
                residue=3*pow(2,i,r)*k % r
                nearest=(2*1024*residue+r)//(2*r)
                observation=(nearest+rng.randrange(-127,128)) % 1024
                difference=(observation*r-1024*residue) % (1024*r)
                errors.append(Fraction(min(difference,1024*r-difference),1024*r))
                observations.append(observation)
            decoded=decode_phase_bins(r,3,observations)
            if max(errors)>=Fraction(1,8) or decoded is None or decoded['scalar']!=k:
                raise AssertionError('robust integer phase decoding failed')
            results.append(dict(order=r,frequency=3,reference_scalar=k,observations=observations,
                                maximum_circular_error=str(max(errors)),decoded=decoded))
    return results


def checked_record(curve,target,result,reference=None):
    if result['status']=='recovered':
        verify_certificate(curve,target,result['certificate'])
        if reference is not None and result['certificate']['scalar']!=reference:
            raise AssertionError('phase recovery differs from the independent reference')
    if result['feature'] is not None and result['feature_calls']!=result['feature']['calls']:
        raise AssertionError('feature evaluation accounting mismatch')
    return dict(curve=asdict(curve),target=target,result=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/fourier_phase_audit.json'))
    args=parser.parse_args()
    cases=SMALL+(Curve(19,2,10,17,(3,9)),Curve(7,0,5,7,(3,2)))
    census=[]
    for curve in cases:
        records=[]
        for k in range(curve.order):
            target=mul(k,curve.generator,curve.p,curve.a)
            result=recover_with_feature(curve,target,sampling_mode='full_orbit')
            if result['status']!='recovered':
                raise AssertionError('full-orbit small control failed')
            records.append(dict(reference_scalar=k,**checked_record(curve,target,result,k)))
        census.append(dict(curve=asdict(curve),records=records))
    print('complete small full-orbit census finished',flush=True)
    fixture=Path('data/interval_norm_instances.json')
    instances=json.loads(fixture.read_text())
    public_full=[];sampled_public=[];controls=[];example=None
    for i,instance in enumerate(instances):
        curve,target=read_instance(instance)
        full=[]
        if i<4:
            for name in ('ordinate','x_threshold'):
                factory=lambda c,a,name=name:PublicFeature(c,a,name)
                result=recover_with_feature(curve,target,factory,sampling_mode='full_orbit')
                if result['status']!='recovered':
                    raise AssertionError('fresh full-orbit public recovery failed')
                full.append(checked_record(curve,target,result))
            factory=lambda c,a:LabelledParityControl(c,a)
            result=recover_with_feature(curve,target,factory,frequency=(curve.order-1)//2,
                                        samples=4096,seed=20261207+i)
            if result['status']!='recovered':
                raise AssertionError('the explicitly charged noisy control failed')
            control=checked_record(curve,target,result)
            # The reference logarithm runs after every recovery in this group.
            reference=bsgs(curve,target)['scalar']
            for record in full+[control]:
                if record['result']['certificate']['scalar']!=reference:
                    raise AssertionError('independent public reference disagrees')
            public_full.extend(full);controls.append(control)
        for name in ('ordinate','x_threshold'):
            factory=lambda c,a,name=name:PublicFeature(c,a,name)
            result=recover_with_feature(curve,target,factory,samples=4096,seed=20261207+i)
            sampled_public.append(checked_record(curve,target,result))
        print(f'r={curve.order}: public target {i%2+1} finished',flush=True)
    sampled_small=[]
    for curve in SMALL:
        for k in (1,curve.order-2):
            target=mul(k,curve.generator,curve.p,curve.a)
            result=recover_with_feature(curve,target,samples=16384,seed=37)
            if result['status']!='recovered':
                raise AssertionError('sampled small public feature failed')
            sampled_small.append(checked_record(curve,target,result,k))
            example=dict(result,curve=asdict(curve),target=target)
    sources=[]
    for path,url,digest,scope in SOURCES:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise AssertionError('pinned phase-reduction source differs')
        sources.append(dict(url=url,sha256=digest,scope=scope))
    paths=('scripts/fourier_phase_oracle.py','scripts/audit_fourier_phase.py')
    report=dict(audit_complete=True,censuses=census,public_full_orbit=public_full,
                sampled_public=sampled_public,sampled_small=sampled_small,
                charged_noisy_controls=controls,decoder_controls=decoder_controls(),sources=sources,
                implementation_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
                fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                conclusion='A sufficiently strong fixed Fourier coefficient supports scalar recovery '
                           'from constant-accuracy dyadic phases. The tested public features do not pass '
                           'the 4096-sample calibration on the larger fixtures. Full-orbit and labelled '
                           'noisy controls have explicitly linear setup or sampling costs. No cheap '
                           'strong feature or below-square-root total recovery has been established.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if example:
        Path('data/fourier_phase_certificate.json').write_text(json.dumps(example,indent=2)+'\n')
        Path('data/fourier_phase_instance.json').write_text(json.dumps(
            {key:example[key] for key in ('curve','target')},indent=2)+'\n')
    print('sampled larger statuses:',{s:sum(v['result']['status']==s for v in sampled_public)
                                      for s in ('recovered','unknown')},flush=True)


if __name__=='__main__':
    main()
