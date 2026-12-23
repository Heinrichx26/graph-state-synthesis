"""Worst-case change in measured cut for a common physical readout channel."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cut:
    # On physical wire i, measured Z has conditional mean s_i Z + b_i.
    # The polynomial uses physical indices even when the output maps differ.
    offset: float
    linear: np.ndarray
    quadratic: np.ndarray

    def evaluate(self,bias):
        return self.offset+self.linear@bias+bias@self.quadratic@bias


def readout_cut(edges,singles,pairs,error,*,weights=None):
    scale = 1-2*error
    a,b = np.sort(edges,axis=1).T
    if weights is None:
        weight = -.5/len(edges)
        offset = .5+weight*np.sum(scale[a]*scale[b]*pairs)
    else:
        weight = -.5*np.asarray(weights)
        offset = np.sum(weight*(scale[a]*scale[b]*pairs-1))
    means = scale*singles
    linear = np.zeros_like(scale)
    np.add.at(linear,a,weight*means[b])
    np.add.at(linear,b,weight*means[a])
    quadratic = np.zeros((len(scale),len(scale)))
    np.add.at(quadratic,(a,b),weight)
    return Cut(offset,linear,quadratic)


def eliminate(linear,quadratic,limit=18):
    """Minimize a binary quadratic function by eliminating low-degree sites."""
    signs = np.array([-1.,1.])
    factors = [((i,),value*signs) for i,value in enumerate(linear) if value]
    for i,j in zip(*np.nonzero(quadratic),strict=True):
        factors.append(((int(i),int(j)),quadratic[i,j]*np.outer(signs,signs)))
    stack = []
    value = 0.
    while factors:
        neighbors = {}
        for scope,_ in factors:
            for i in scope:
                neighbors.setdefault(i,set()).update(scope)
        q = min(neighbors,key=lambda i:(len(neighbors[i]),i))
        others = tuple(sorted(neighbors[q]-{q}))
        if len(others)>limit:
            raise ValueError('readout interaction graph exceeds elimination limit')
        scope = tuple(sorted(neighbors[q]))
        table = np.zeros((2,)*len(scope))
        kept = []
        for variables,cost in factors:
            if q in variables:
                shape = tuple(2 if i in variables else 1 for i in scope)
                table += cost.reshape(shape)
            else:
                kept.append((variables,cost))
        axis = scope.index(q)
        stack.append((q,others,np.asarray(table.argmin(axis=axis))))
        reduced = table.min(axis=axis)
        if others:
            kept.append((others,reduced))
        else:
            value += float(reduced)
        factors = kept
    assignment = np.zeros(len(linear),dtype=int)
    for q,others,choice in reversed(stack):
        assignment[q] = choice[tuple(assignment[i] for i in others)]
    return value,signs[assignment],max((len(t) for _,t,_ in stack),default=0)


def guarantee(candidate,reference,error,*,exhaustive=False):
    # With fixed mean e, both conditional probabilities are in [0,1] iff
    # |b| <= 2 min(e,1-e). The difference is affine in each bias separately,
    # so a minimizing endpoint assignment exists. Common edges cancel.
    radius = 2*np.minimum(error,1-error)
    linear = (candidate.linear-reference.linear)*radius
    quadratic = (candidate.quadratic-reference.quadratic)*np.outer(radius,radius)
    center = candidate.offset-reference.offset
    loose = center-np.abs(linear).sum()-np.abs(quadratic).sum()
    change,signs,width = eliminate(linear,quadratic)
    value = center+change
    witness = radius*signs
    realized = candidate.evaluate(witness)-reference.evaluate(witness)
    if abs(value-realized)>1e-12 or value<loose-1e-12 or value>center+1e-12:
        raise ValueError('invalid readout bound or witness')
    if exhaustive:
        bits = np.arange(len(error))
        masks = np.arange(1<<len(error))[:,None]
        corners = 2*((masks>>bits)&1)-1
        costs = center+np.sum(corners*(linear+corners@quadratic),axis=1)
        if abs(value-costs.min())>1e-12:
            raise ValueError('elimination disagrees with exhaustive enumeration')
    return value,loose,width


def choose(cuts,reference,proposals,error,*,exhaustive=False):
    """Select a route using only mean error rates and the proposed circuits."""
    gaps = {reference:0.}
    loose = {reference:0.}
    width = 0
    for key in proposals:
        gaps[key],loose[key],degree = guarantee(cuts[key],cuts[reference],error,exhaustive=exhaustive)
        width = max(width,degree)
    best = max(gaps,key=gaps.get)
    simple = max(loose,key=loose.get)
    if gaps[best]<=1e-12:
        best = reference
    if loose[simple]<=1e-12:
        simple = reference
    return best,simple,gaps,loose,width


def portfolio(cuts,controls,gaps,error,*,exhaustive=False):
    """Maximize the improvement over a control chosen after seeing the bias.

    The worst case for a candidate is the minimum over controls of its
    pairwise worst case. Its gap against the nominal champion is an upper
    bound, so alternatives can be discarded without evaluating all pairs.
    """
    reference, = (key for key in controls if key in gaps)
    if abs(gaps[reference])>1e-12 or cuts[reference].offset<max(cuts[k].offset for k in controls):
        raise ValueError('expected the nominal control as the reference')
    best,margin = reference,0.
    pairs = 0
    for key in sorted(gaps,key=gaps.get,reverse=True):
        value = gaps[key]
        if value<=margin+1e-12:
            break
        for other in controls:
            if other==reference:
                continue
            bound,_,_ = guarantee(cuts[key],cuts[other],error,exhaustive=exhaustive)
            pairs += 1
            value = min(value,bound)
            if value<=margin+1e-12:
                break
        if value>margin+1e-12:
            best,margin = key,value
    if exhaustive:
        bits = np.arange(len(error))
        signs = 2*((np.arange(1<<len(error))[:,None]>>bits)&1)-1
        corners = signs*(2*np.minimum(error,1-error))
        scores = {k:c.offset+np.sum(corners*(c.linear+corners@c.quadratic),axis=1) for k,c in cuts.items()}
        benchmark = np.max([scores[k] for k in controls],axis=0)
        optimal = max(0.,max(np.min(scores[k]-benchmark) for k in gaps))
        if abs(optimal-margin)>1e-11:
            raise ValueError('adaptive portfolio and exhaustive replay disagree')
    return best,margin,pairs
