"""Jointly delete a physical exchange and change the initial assignment."""
from dataclasses import dataclass
from itertools import combinations

from .bus_coupling import pair


def edge_mask(width,a,b):
    return (1<<(a*width+b)) | (1<<(b*width+a))


def transpose(bits,transposition):
    # The symmetric contact matrix is stored in a row-major integer.
    # Swapping two labels permutes two rows and the same two columns.
    row,vertical,column,horizontal = transposition
    diff = (bits^(bits>>vertical)) & row
    bits ^= diff | (diff<<vertical)
    diff = (bits^(bits>>horizontal)) & column
    return bits ^ diff ^ (diff<<horizontal)


@dataclass(frozen=True)
class Placement:
    initial: tuple
    path: tuple
    unpaired: int
    edits: int
    relabels: int

    @property
    def cx(self):
        return 3*len(self.path)+2*self.unpaired


class ExchangeEdits:
    def __init__(self,width,edges,prices):
        self.width = width
        self.prices = prices
        self.pairs = tuple(combinations(range(width),2))
        self.mask = {(a,b):edge_mask(width,a,b) for a,b in self.pairs}
        self.target = sum(self.mask[pair(a,b)] for a,b in edges)
        row = (1<<width)-1
        column = sum(1<<(width*i) for i in range(width))
        self.perm = {(a,b):(row<<(a*width),(b-a)*width,column<<a,b-a) for a,b in self.pairs}
        self.demands = {None:self.target}
        self.demands.update({p:transpose(self.target,t) for p,t in self.perm.items()})
        # Every repair must move at least one endpoint of a missed edge.
        self.incident = {p:tuple(q for q in self.pairs if p[0] in q or p[1] in q) for p in self.pairs}

    def timeline(self,initial,path):
        tokens = [initial.index(q) for q in range(self.width)]
        adjacent = sum(self.mask[pair(tokens[a],tokens[b])] for a,b in self.prices)
        contacts = [adjacent]
        exchanges = []
        for a,b in path:
            edge = pair(tokens[a],tokens[b])
            exchanges.append(edge)
            tokens[a],tokens[b] = tokens[b],tokens[a]
            adjacent = transpose(adjacent,self.perm[edge])
            contacts.append(adjacent)
        return contacts,exchanges

    def deletions(self,contacts,exchanges):
        suffix = [None]*len(exchanges)
        reached = crossed = 0
        for i in range(len(exchanges)-1,-1,-1):
            reached |= contacts[i+1]
            suffix[i] = reached,crossed
            crossed |= self.mask[exchanges[i]]
        prior = used = 0
        for i,edge in enumerate(exchanges):
            prior |= contacts[i]
            # Without exchange i, precisely its two labels trade names in
            # every later observation. The preceding observations are fixed.
            relabel = self.perm[edge]
            seen,touched = suffix[i]
            yield i,prior|transpose(seen,relabel),used|transpose(touched,relabel)
            used |= self.mask[edge]

    def replacements(self,seen,allow_relabel):
        missing = self.target & ~seen
        if not missing:
            yield None
            options = self.pairs
        else:
            a,b = divmod(missing.bit_length()-1,self.width)
            options = self.incident[pair(a,b)]
        if allow_relabel:
            for swap in options:
                if not self.demands[swap] & ~seen:
                    yield swap

    def best_deletion(self,contacts,exchanges,path,allow_relabel):
        best = None
        best_key = None
        for i,seen,crossed in self.deletions(contacts,exchanges):
            duration,risk = self.prices[path[i]]
            for swap in self.replacements(seen,allow_relabel):
                unpaired = (self.demands[swap] & ~crossed).bit_count()//2
                key = unpaired,-risk,-duration,swap is not None
                if best is None or key<best_key:
                    best = i,swap,unpaired
                    best_key = key
        return best

    def descend(self,initial,path,*,allow_relabel=True):
        initial = list(initial)
        contacts,exchanges = self.timeline(initial,path)
        seen = crossed = 0
        for item in contacts:
            seen |= item
        for edge in exchanges:
            crossed |= self.mask[edge]
        if self.target & ~seen:
            raise ValueError('initial trajectory does not cover the demand')
        current = Placement(tuple(initial),path,(self.target & ~crossed).bit_count()//2,0,0)
        while path:
            change = self.best_deletion(contacts,exchanges,path,allow_relabel)
            if change is None:
                break
            index,swap,unpaired = change
            if 3*(len(path)-1)+2*unpaired>=current.cx:
                break
            path = path[:index]+path[index+1:]
            if swap is not None:
                i,j = swap
                initial[i],initial[j] = initial[j],initial[i]
            current = Placement(tuple(initial),path,unpaired,current.edits+1,current.relabels+int(swap is not None))
            contacts,exchanges = self.timeline(initial,path)
        return current
