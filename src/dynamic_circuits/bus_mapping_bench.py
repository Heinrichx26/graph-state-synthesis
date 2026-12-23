"""Additional control-only trajectories, including a common retiming pass."""
from time import perf_counter

from .bus_contact_scheduler import optimize
from .bus_coupling import pair, schedules
from .bus_hail import hail
from .bus_rotation import emit
from .bus_tango import tango


def comparisons(prices,edges,angle,mixer,seed,record):
    width = prices.width
    stats = []
    for name in ('hail','tango'):
        start = perf_counter()
        plan,count = hail(width,edges) if name=='hail' else tango(width,edges,seed)
        initial = list(plan.initial)
        mapped = sorted(pair(initial[a],initial[b]) for a,b in edges)
        path = tuple((a,b) for kind,a,b in plan.actions if kind!='cz')
        if len(path)!=plan.exchanges:
            raise ValueError('incorrect swap count')
        for method in (name,'fixed','scheduled_fixed'):
            optimal = None
            if method==name:
                actions = plan.actions
            elif method=='fixed':
                actions = min(schedules(width,path,mapped,prices.rotations),key=prices.rank)
            else:
                actions,info = optimize(prices,mapped,path)
                optimal = info['optimal']
            route = emit(method,0,actions,mapped,initial,angle,mixer)
            record(method,name,0,initial,route,path,perf_counter()-start,macro=prices.rank(actions)[2])
            stats.append(dict(traversals=count,exchanges=plan.exchanges,depth=plan.depth,optimal=optimal))
            start = perf_counter()
    return stats
