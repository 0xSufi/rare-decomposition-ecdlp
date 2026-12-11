#!/usr/bin/env python3
"""MOV reduction for the supersingular curve y^2=x^3+x over F_p, p=3 mod 4.

This targets intentionally weak curve parameters with embedding degree two. It
does not apply to secp256k1 or P-256. Elements of F_{p^2} are pairs a+b*i with
i^2=-1. The reduced Tate pairing plus the distortion map sends an ECDLP to
the multiplicative subgroup of F_{p^2} of the same order.
"""

import argparse
import json
from math import isqrt
from pathlib import Path

if __package__:
    from .relation_oracle import read_instance
else:
    from relation_oracle import read_instance


def fadd(x,y,p):return ((x[0]+y[0])%p,(x[1]+y[1])%p)
def fneg(x,p):return (-x[0]%p,-x[1]%p)
def fsub(x,y,p):return fadd(x,fneg(y,p),p)
def fmul(x,y,p):return ((x[0]*y[0]-x[1]*y[1])%p,(x[0]*y[1]+x[1]*y[0])%p)
def fconj(x,p):return (x[0]%p,-x[1]%p)


def finv(x,p):
    norm=(x[0]*x[0]+x[1]*x[1])%p
    if not norm:raise ZeroDivisionError('zero in F_{p^2}')
    scale=pow(norm,-1,p)
    return (x[0]*scale%p,-x[1]*scale%p)


def fpow(x,n,p):
    if n<0:return fpow(finv(x,p),-n,p)
    out=(1,0)
    while n:
        if n&1:out=fmul(out,x,p)
        x=fmul(x,x,p);n>>=1
    return out


def eadd(P,Q,p,a=1):
    if P is None:return Q
    if Q is None:return P
    x1,y1=P;x2,y2=Q
    if x1==x2 and (y1+y2)%p==0:return None
    if P==Q:
        if y1%p==0:return None
        slope=(3*x1*x1+a)*pow(2*y1,-1,p)%p
    else:slope=(y2-y1)*pow((x2-x1)%p,-1,p)%p
    x3=(slope*slope-x1-x2)%p
    return x3,(slope*(x1-x3)-y1)%p


def emul(n,P,p,a=1):
    if n<0:
        if P is None:return None
        return emul(-n,(P[0],-P[1]%p),p,a)
    out=None
    while n:
        if n&1:out=eadd(out,P,p,a)
        P=eadd(P,P,p,a);n>>=1
    return out


def qadd(P,Q,p):
    if P is None:return Q
    if Q is None:return P
    x1,y1=P;x2,y2=Q
    if x1==x2 and fadd(y1,y2,p)==(0,0):return None
    if P==Q:
        if y1==(0,0):return None
        slope=fmul(fadd(fmul((3,0),fmul(x1,x1,p),p),(1,0),p),
                   finv(fmul((2,0),y1,p),p),p)
    else:slope=fmul(fsub(y2,y1,p),finv(fsub(x2,x1,p),p),p)
    x3=fsub(fsub(fmul(slope,slope,p),x1,p),x2,p)
    y3=fsub(fmul(slope,fsub(x1,x3,p),p),y1,p)
    return x3,y3


def qmul(n,P,p):
    if n<0:
        if P is None:return None
        return qmul(-n,(P[0],fneg(P[1],p)),p)
    out=None
    while n:
        if n&1:out=qadd(out,P,p)
        P=qadd(P,P,p);n>>=1
    return out


def line_quotient(A,B,Q,p):
    """Evaluate l_{A,B}(Q)/v_{A+B}(Q), with v_O=1."""
    x1,y1=A;x2,y2=B
    if x1==x2 and fadd(y1,y2,p)==(0,0):
        line=fsub(Q[0],x1,p);C=None
    else:
        if A==B:
            slope=fmul(fadd(fmul((3,0),fmul(x1,x1,p),p),(1,0),p),
                       finv(fmul((2,0),y1,p),p),p)
        else:slope=fmul(fsub(y2,y1,p),finv(fsub(x2,x1,p),p),p)
        line=fsub(fsub(Q[1],y1,p),fmul(slope,fsub(Q[0],x1,p),p),p)
        x3=fsub(fsub(fmul(slope,slope,p),x1,p),x2,p)
        y3=fsub(fmul(slope,fsub(x1,x3,p),p),y1,p)
        C=(x3,y3)
    if line==(0,0):raise ZeroDivisionError('Miller line vanishes at evaluation point')
    if C is None:return line
    vertical=fsub(Q[0],C[0],p)
    if vertical==(0,0):raise ZeroDivisionError('Miller vertical line vanishes at evaluation point')
    return fmul(line,finv(vertical,p),p)


def miller(n,P,Q,p):
    """Miller function f_{n,P}(Q), using affine points over F_{p^2}."""
    if n<1 or P is None or Q is None:raise ValueError('invalid Miller input')
    V=P;f=(1,0)
    for bit in bin(n)[3:]:
        g=line_quotient(V,V,Q,p)
        f=fmul(fmul(f,f,p),g,p);V=qadd(V,V,p)
        if bit=='1':
            g=line_quotient(V,P,Q,p)
            f=fmul(f,g,p);V=qadd(V,P,p)
    return f


def distortion(P,p):
    if P is None:return None
    x,y=P
    # (x,y) -> (-x, i*y), i^2=-1. For p=3 mod 4 this is defined over Fp^2.
    return ((-x%p,0),(0,y%p))


def reduced_tate(P,Q,r,p):
    f=miller(r,((P[0],0),(P[1],0)),Q,p)
    return fpow(f,(p*p-1)//r,p)


def bsgs(base,target,order,p,max_entries=2_000_000):
    width=isqrt(order)
    if width*width<order:width+=1
    if width>max_entries:raise ValueError('BSGS table cap exceeded; pairing reduction is still returned')
    table={};value=(1,0)
    for j in range(width):
        table.setdefault(value,j);value=fmul(value,base,p)
    stride=fpow(base,-width,p);gamma=target
    for i in range((order+width-1)//width+1):
        j=table.get(gamma)
        if j is not None:
            k=i*width+j
            if k<order and fpow(base,k,p)==target:
                return k,dict(baby_steps=width,giant_steps=i+1)
        gamma=fmul(gamma,stride,p)
    raise ValueError('target is not in the generated pairing subgroup')


def mov_reduce(instance,max_bsgs_entries=2_000_000):
    curve,target=read_instance(instance);p,r=curve.p,curve.order
    if p%4!=3 or curve.a%p!=1 or curve.b%p!=0:
        raise ValueError('the curve must be y^2=x^3+x with p=3 mod 4')
    if not curve.contains(curve.generator) or not curve.contains(target):
        raise ValueError('invalid curve point')
    P,Q=curve.generator,target
    if P is None:raise ValueError('the generator must not be the identity')
    if Q is None:
        return dict(method='MOV reduced Tate pairing, embedding degree 2',p=p,order=r,
                    field_modulus=[1,0,1],embedding_degree=2,
                    generator_pairing=[1,0],target_pairing=[1,0],
                    pairing_order_check=True,field_bits=(p*p).bit_length(),
                    bsgs_entries_cap=max_bsgs_entries,status='recovered',scalar=0,
                    certificate=dict(scalar=0),finite_field_solver='identity target',
                    relation_verified=True)
    if emul(r,P,p) is not None or emul(r,Q,p) is not None:
        raise ValueError('input points are not in the claimed order-r subgroup')
    D=distortion(P,p)
    if qmul(r,D,p) is not None:raise ValueError('distortion point is not r-torsion')
    alpha=reduced_tate(P,D,r,p)
    beta=reduced_tate(Q,D,r,p)
    if alpha==(1,0) or fpow(alpha,r,p)!=(1,0):
        raise ValueError('pairing did not produce an element of order r')
    if fpow(beta,r,p)!=(1,0):
        raise ValueError('target pairing is not in the claimed order-r subgroup')
    report=dict(method='MOV reduced Tate pairing, embedding degree 2',p=p,order=r,
        field_modulus=[1,0,1],embedding_degree=2,generator_pairing=list(alpha),
        target_pairing=list(beta),pairing_order_check=True,target_pairing_order_check=True,
        field_bits=(p*p).bit_length(),bsgs_entries_cap=max_bsgs_entries)
    try:
        scalar,cost=bsgs(alpha,beta,r,p,max_bsgs_entries)
        if emul(scalar,P,p)!=Q:raise AssertionError('MOV scalar failed the original curve relation')
        report.update(status='recovered',scalar=scalar,certificate=dict(scalar=scalar),
                      finite_field_solver='baby-step giant-step',solver_cost=cost,
                      relation_verified=True)
    except ValueError as exc:
        if str(exc)!='BSGS table cap exceeded; pairing reduction is still returned':raise
        report.update(status='reduced_only',reason=str(exc),relation_verified=False)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--max-bsgs-entries',type=int,default=2_000_000)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=mov_reduce(json.loads(args.instance.read_text()),args.max_bsgs_entries)
    encoded=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(encoded)
    else:print(encoded,end='')
    raise SystemExit(0)


if __name__=='__main__':main()
