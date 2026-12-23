"""Minimize duration of a fixed trajectory with alternative interaction windows."""
from collections import defaultdict

from ortools.sat.python import cp_model

from .bus_coupling import pair, schedules


def windows(width,edges,path,links):
    # A contact interval persists until one of its two wires moves. Express
    # each slot using the preceding and following exchange on both wires.
    after = [None]*(len(path)+1)
    future = [None]*width
    after[-1] = tuple(future)
    for i in range(len(path)-1,-1,-1):
        a,b = path[i]
        future[a] = future[b] = i
        after[i] = tuple(future)
    before = [None]*width
    tokens = list(range(width))
    crossing = {}
    contacts = defaultdict(list)
    incident = defaultdict(set)
    active = set(links)
    for a,b in links:
        incident[a].add((a,b))
        incident[b].add((a,b))
    for i in range(len(path)+1):
        for a,b in sorted(active):
            key = pair(tokens[a],tokens[b])
            if key in edges:
                slot = (a,b),(before[a],before[b]),(after[i][a],after[i][b])
                contacts[key].append(slot)
        if i<len(path):
            a,b = path[i]
            key = pair(tokens[a],tokens[b])
            if key in edges:
                crossing.setdefault(key,i)
            tokens[a],tokens[b] = tokens[b],tokens[a]
            before[a] = before[b] = i
            active = incident[a] | incident[b]
    if set(contacts)!=edges:
        raise ValueError('missing contact interval')
    return set(crossing.values()),[contacts[e] for e in sorted(edges-crossing.keys())]


def optimize(prices,edges,path):
    fallback = min(schedules(prices.width,path,edges,prices.rotations),key=lambda a:prices.rank(a)[1])
    _,upper,count = prices.rank(fallback)
    fused,choices = windows(prices.width,set(edges),path,prices.swaps)
    model = cp_model.CpModel()
    finish = model.new_int_var(0,upper,'finish')
    intervals = defaultdict(list)
    variables = []
    penalties = []
    limit = 1

    def operation(kind,edge,optional=None):
        duration,_ = prices.costs[kind][edge]
        start = model.new_int_var(0,upper-duration,'')
        end = start+duration
        if optional is None:
            interval = model.new_fixed_size_interval_var(start,duration,'')
            model.add(end<=finish)
        else:
            interval = model.new_optional_fixed_size_interval_var(start,duration,optional,'')
            model.add(end<=finish).only_enforce_if(optional)
        for wire in edge:
            intervals[wire].append(interval)
        variables.append((start,(kind,*edge),optional))
        return start,end

    prior = {}
    exchanges = []
    for index,edge in enumerate(path):
        start,end = operation('fused' if index in fused else 'swap',edge)
        for q in edge:
            if q in prior:
                model.add(start>=prior[q])
            prior[q] = end
        exchanges.append((start,end))
    for alternatives in choices:
        switches = []
        losses = []
        for edge,left,right in alternatives:
            duration,loss = prices.rotations[edge]
            if duration>upper:
                continue
            flag = model.new_bool_var('')
            start,end = operation('cz',edge,flag)
            for j in left:
                if j is not None:
                    model.add(start>=exchanges[j][1]).only_enforce_if(flag)
            for j in right:
                if j is not None:
                    model.add(end<=exchanges[j][0]).only_enforce_if(flag)
            switches.append(flag)
            losses.append(round(1e6*loss))
            penalties.append(losses[-1]*flag)
        model.add_exactly_one(switches)
        limit += max(losses)
    for intervals_on_wire in intervals.values():
        model.add_no_overlap(intervals_on_wire)
    model.minimize(limit*finish+sum(penalties))
    solver = cp_model.CpSolver()
    solver.parameters.max_deterministic_time = .15
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 691
    status = solver.solve(model)
    if status==cp_model.UNKNOWN:
        return fallback,dict(optimal=False,timeout=True,bound=0,delay=upper,prior_delay=upper)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        raise ValueError('unusable contact schedule: '+solver.status_name(status))
    timed = [(solver.value(start),action) for start,action,flag in variables
             if flag is None or solver.value(flag)]
    actions = tuple(action for _,action in sorted(timed))
    _,duration,gates = prices.rank(actions)
    bound = int(solver.best_objective_bound//limit)
    if gates!=count or not bound<=duration<=solver.value(finish)<=upper:
        raise ValueError('invalid macro schedule')
    return actions,dict(optimal=status==cp_model.OPTIMAL,timeout=False,bound=bound,delay=duration,prior_delay=upper)
