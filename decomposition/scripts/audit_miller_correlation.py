#!/usr/bin/env python3
"""Independent expanded-function and explicit-field checks of the correlation."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from lang_fiber_oracle import LangFiber,new_stats
from miller_correlation import evaluate_correlation,first_coefficient
from relation_oracle import Arithmetic,Curve,read_instance
from toy_experiment import add,mul


SMALL = (Curve(5,2,1,7,(0,1)),Curve(13,0,2,19,(1,4)),Curve(31,0,3,43,(1,2)))
ANOMALOUS = Curve(7,0,5,7,(3,2))
SOURCE_URL = 'https://matwbn.icm.edu.pl/ksiazki/aa/aa79/aa7911.pdf'
SOURCE_SHA256 = '651a755ce536807a0102bb826613d08a19f7f27e98f3f28dba27fcd034373628'


def reference_slope(curve,P,Q):
    if P is None or Q is None or (P[0]==Q[0] and (P[1]+Q[1]) % curve.p==0):
        return 0
    if P==Q:
        return (3*P[0]**2+curve.a)*pow(2*P[1],-1,curve.p) % curve.p
    return (Q[1]-P[1])*pow(Q[0]-P[0],-1,curve.p) % curve.p


def expanded_coefficient(curve,P,index):
    """Linear-chain, full rational-function diagnostic; no binary recurrence.

    Write f=(A(X)+Y*B(X))/D(X) and read its first Laurent coefficient at O
    from x=z^-2+O(z^2), y=-z^-3+O(z). Degrees grow with the index. Neither
    this routine nor the extension-field diagnostic enters the evaluator.
    """
    from flint import fmpz_mod_poly_ctx
    ctx = fmpz_mod_poly_ctx(curve.p)
    X,one,zero = ctx([0,1]),ctx(1),ctx(0)
    cubic = X**3+curve.a*X+curve.b
    A,B,D = one,zero,one
    current = P
    for _ in range(1,index):
        result = add(current,P,curve.p,curve.a)
        if current is None or P is None:
            pass
        elif result is None:
            A,B = A*(X-P[0]),B*(X-P[0])
        else:
            slope = reference_slope(curve,current,P)
            line = -current[1]-slope*(X-current[0])
            A,B,D = A*line+cubic*B,A+B*line,D*(X-result[0])
        current = result
    wa = 2*A.degree() if A else -10**9
    wb = 2*B.degree()+3 if B else -10**9
    if wa>wb:
        value = -int(B[B.degree()])*pow(int(A[A.degree()]),-1,curve.p) % curve.p if wa==wb+1 else 0
    else:
        value = -int(A[A.degree()])*pow(int(B[B.degree()]),-1,curve.p) % curve.p if wb==wa+1 else 0
    derivative_identity = None
    if index==curve.order:
        # Cross-multiply D_T(log f)=r*K_P+c(P) in F_p(X,Y), Y^2=cubic.
        da = (cubic.derivative()*B+2*cubic*B.derivative())*D-2*cubic*B*D.derivative()
        db = 2*A.derivative()*D-2*A*D.derivative()
        constant = curve.order*P[1]+value*(X-P[0])
        derivative_identity = (da*(X-P[0])==D*(A*constant+cubic*B*curve.order) and
                               db*(X-P[0])==D*(A*curve.order+B*constant))
        if not derivative_identity:
            raise AssertionError('the target logarithmic derivative identity failed')
    return dict(coefficient=value,pole_order=max(wa,wb)-2*D.degree(),
                logarithmic_derivative_identity=derivative_identity,
                max_polynomial_degree=max(A.degree(),B.degree(),D.degree()))


def field_correlation(field,Q):
    """Slow exact trace in F_(p^r), evaluated from actual field operations."""
    current = field.base
    result = field.ctx(0)
    kernel_trace = field.ctx(0)
    for _ in range(field.curve.order):
        shifted = field.translate(current,Q,new_stats())
        x,y = current
        xx,_ = shifted
        result = (result+x*xx-Q[0]*(x+xx)) % field.modulus
        kernel_trace = (kernel_trace+(y-Q[1])*(x-Q[0]).inverse_mod(field.modulus)) % field.modulus
        current = field.frobenius(current,new_stats())
    if result.degree()>0 or kernel_trace.degree()>0:
        raise AssertionError('the field trace is not rational')
    return int(result[0]),int(kernel_trace[0])


def audit_curve(curve):
    points = [mul(k,curve.generator,curve.p,curve.a) for k in range(curve.order)]
    coefficients = [0]
    field = LangFiber(curve)
    rows = []
    for k,Q in enumerate(points[1:],1):
        result = evaluate_correlation(curve,Q)
        coefficient = result['first_laurent_coefficient']
        expanded = expanded_coefficient(curve,Q,curve.order)
        explicit_trace,kernel_trace = field_correlation(field,Q)
        assert coefficient==expanded['coefficient'] and expanded['pole_order']==curve.order
        assert result['centered_correlation']==explicit_trace
        # K_{-Q} has trace -c(-Q)=c(Q).
        assert kernel_trace==coefficient
        coefficients.append(coefficient)
        rows.append(dict(reference_scalar=k,target=Q,result=result,expanded=expanded,
                         explicit_field_trace=explicit_trace,explicit_kernel_trace=kernel_trace))
    nonzero_defects = 0
    for i,P in enumerate(points):
        for j,Q in enumerate(points):
            defect = (coefficients[(i+j) % curve.order]-coefficients[i]-coefficients[j]) % curve.p
            assert defect==-curve.order*reference_slope(curve,P,Q) % curve.p
            nonzero_defects += int(defect!=0)
    anomalous_recoveries = []
    if curve.p==curve.order:
        assert coefficients[1]!=0 and nonzero_defects==0
        for k,c in enumerate(coefficients):
            scalar = c*pow(coefficients[1],-1,curve.p) % curve.p
            assert scalar==k and mul(scalar,curve.generator,curve.p,curve.a)==points[k]
            anomalous_recoveries.append(scalar)
    return dict(curve=asdict(curve),rows=rows,cocycle_pairs=curve.order**2,
                nonzero_additivity_defects=nonzero_defects,distinct_finite_coefficients=len(set(coefficients[1:])),
                anomalous_control_scalars=anomalous_recoveries,
                diagnostic_scope='Explicit fields, linear chains, and full pair enumeration are '
                                 'correctness diagnostics only; excluded from public evaluator cost.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/miller_correlation_audit.json'))
    args = parser.parse_args()
    censuses = [audit_curve(c) for c in SMALL+(ANOMALOUS,)]
    fixture_path = Path('data/interval_norm_instances.json')
    public = []
    for instance in json.loads(fixture_path.read_text()):
        curve,target = read_instance(instance)
        result = evaluate_correlation(curve,target)
        public.append(dict(instance=instance,result=result))
        print(f"r={curve.order}: coefficient={result['first_laurent_coefficient']}, "
              f"correlation={result['centered_correlation']}, {result['miller_steps']} Miller steps",flush=True)
    curve = SMALL[2]
    c1 = evaluate_correlation(curve,curve.generator)['first_laurent_coefficient']
    Q = mul(2,curve.generator,curve.p,curve.a)
    c2 = evaluate_correlation(curve,Q)['first_laurent_coefficient']
    ratio = c2*pow(c1,-1,curve.p) % curve.p
    assert ratio!=2 and mul(ratio,curve.generator,curve.p,curve.a)!=Q
    script = Path(__file__).with_name('miller_correlation.py')
    source = Path('build/sources/voloch-zeta-published.pdf')
    if source.exists() and hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise AssertionError('source differs from the inspected published copy')
    report = dict(audit_complete=True,status='cheap_correlation_with_nonadditive_coefficient',
                  censuses=censuses,public_trials=public,
                  ratio_counterexample=dict(curve=asdict(curve),target=Q,true_scalar=2,
                                            generator_coefficient=c1,target_coefficient=c2,
                                            incorrect_ratio=ratio,point_verification_rejects_ratio=True),
                  oracle_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                  fixtures_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  source=dict(url=SOURCE_URL,sha256=SOURCE_SHA256,local_copy_verified=source.exists(),
                              scope='Section 2, Proposition 2: zeta-type addition law with a slope term; '
                                    'Section 3: logarithmic-derivative description of characteristic-p '
                                    'quasi-periods. The Miller coefficient normalization and centered '
                                    'trace identity are derived and audited here.'),
                  conclusion='The centered two-point trace can be evaluated in O(log r) field '
                             'operations on validated input without an extension or subgroup scan. '
                             'Its first Laurent coefficient obeys a slope cocycle. Subtracting any '
                             'exact correction with the same cocycle leaves a homomorphism into '
                             'additive F_p, hence zero when r differs from p. The anomalous control '
                             'has r=p and does recover scalars; it does not satisfy the general goal.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"Verified {sum(len(c['rows']) for c in censuses)} explicit-field correlations and "
          f"{sum(c['cocycle_pairs'] for c in censuses)} addition-law cases.",flush=True)


if __name__=='__main__':
    main()
