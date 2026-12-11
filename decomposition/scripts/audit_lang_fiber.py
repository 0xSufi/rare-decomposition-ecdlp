#!/usr/bin/env python3
"""Audit the exact Frobenius transfer and the explicit extension's cost."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from lang_fiber_oracle import LangFiber,new_stats,solve_lang_fiber
from relation_oracle import Curve,read_instance,verify_certificate
from toy_experiment import mul


SOURCE_URL = 'https://arxiv.org/pdf/2206.10327v1'
SOURCE_SHA256 = 'e30f44a188e3f498eb0220c9be63b8ecd5c9896aeda93f820f362e5cd8a5414c'


def audit_small(curve):
    field = LangFiber(curve)
    X = field.ctx([0,1])
    assert field.raw.gcd(field.raw.derivative())==1
    assert field.modulus.is_irreducible()
    assert field.modulus*field.quadratic_part==field.raw
    assert X.powmod(curve.p**2,field.quadratic_part)==X % field.quadratic_part
    rows = []
    trace,norm = field.ctx(0),field.ctx(1)
    current = field.base
    seen = set()
    for k in range(curve.order):
        target = mul(k,curve.generator,curve.p,curve.a)
        translated = field.translate(field.base,target,new_stats())
        assert current==translated
        seen.add(tuple(int(c) for c in current[0]))
        result = field.query(target)
        assert result['status']=='recovered' and result['certificate']['scalar']==k
        verify_certificate(curve,target,result['certificate'])
        rows.append(dict(reference_scalar=k,target=target,result=result))
        trace += current[0]
        norm = norm*current[0] % field.modulus
        current = field.frobenius(current,new_stats())
    assert len(seen)==curve.order and current==field.base
    assert trace==-field.modulus[curve.order-1] and norm==-field.modulus[0]
    return dict(curve=asdict(curve),metadata=field.metadata(),
                modulus=[int(c) for c in field.modulus],
                ordinate=[int(c) for c in field.base[1]],
                irreducible=True,raw_squarefree=True,full_signed_orbit_verified=True,
                abscissa_trace=int(trace[0]),abscissa_norm=int(norm[0]),
                rows=rows,cost_scope='One field reused for exhaustive correctness diagnostics; '
                                     'these timings are not fresh scalar-recovery comparisons.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/lang_fiber_audit.json'))
    parser.add_argument('--search-ms',type=int,default=5000)
    parser.add_argument('--max-field-degree',type=int,default=4096)
    args = parser.parse_args()
    if args.search_ms<=0 or args.max_field_degree<1:
        parser.error('positive search and field-degree limits are required')
    small = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
    censuses = [audit_small(curve) for curve in small]
    fixture_path = Path('data/interval_norm_instances.json')
    fixtures = json.loads(fixture_path.read_text())
    public = []
    last_success = None
    for instance in fixtures:
        curve,target = read_instance(instance)
        result = solve_lang_fiber(curve,target,args.search_ms/1000,args.max_field_degree)
        if result['status']=='recovered':
            verify_certificate(curve,target,result['certificate'])
            last_success = dict(result,curve=instance['curve'],target=target)
        public.append(dict(instance=instance,result=result))
        print(f"r={curve.order}, trial={instance['trial']}: {result['status']} "
              f"{result['reason']} ({result['seconds']:.3f}s)",flush=True)
    source = Path('build/sources/lido-elliptic-presentations-v1.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from the inspected version')
    script = Path(__file__).with_name('lang_fiber_oracle.py')
    report = dict(audit_complete=True,status='exact_transfer_with_linear_degree_field',
                  search_ms=args.search_ms,max_field_degree=args.max_field_degree,
                  censuses=censuses,public_trials=public,
                  public_status_counts=dict(Counter(row['result']['status'] for row in public)),
                  public_reason_counts=dict(Counter(row['result']['reason'] for row in public)),
                  fixtures_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  oracle_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Section 2, equation (2.1) and Remark 2.3: elliptic presentations, '
                                    'Frobenius orbits and their field degrees. The S3/gcd extraction '
                                    'and charged ECDLP diagnostic are supplied here.'),
                  conclusion='The exact transfer pi^k(R)=R+Q recovers scalars without a supplied '
                             'target logarithm. The explicit field has degree r and its dense '
                             'modulus has r+1 coefficient slots, already above square-root cost. '
                             'Trace and norm of a base-field rational function of the point are '
                             'unchanged by target translation because it permutes the complete '
                             'Frobenius orbit. Correlations between the two points are not covered. '
                             'This does not rule out '
                             'compressed extension representations or other ECDLP algorithms.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if last_success is not None:
        certificate_path = args.output.with_name('lang_fiber_certificate.json')
        certificate_path.write_text(json.dumps(last_success,indent=2)+'\n')
        args.output.with_name('lang_fiber_instance.json').write_text(json.dumps(
            dict(curve=last_success['curve'],target=last_success['target']),indent=2)+'\n')
    print(f"Verified {sum(len(c['rows']) for c in censuses)} small target recoveries; "
          f"public counts {report['public_status_counts']}.",flush=True)


if __name__=='__main__':
    main()
