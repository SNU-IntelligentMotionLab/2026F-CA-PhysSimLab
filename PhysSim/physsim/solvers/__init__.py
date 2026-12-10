from physsim.solvers import explicit_euler, explicit_rk4, pbd, xpbd

SOLVERS = [explicit_euler, explicit_rk4, pbd, xpbd]
METHODS = [s.NAME for s in SOLVERS]
