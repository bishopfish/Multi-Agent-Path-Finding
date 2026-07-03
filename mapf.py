from mip import Model, MINIMIZE, BINARY, LinExpr, OptimizationStatus, xsum
from memory_profiler import memory_usage 
import queue, copy, time
# Attempts to use integer linear programming (ILP) to solve multi-agent path-finding problems.

# The format for a variable is [AGENT][TIMESLOT][XCOORDINATE][YCOORDINATE]. A variable's value is 1 if the agent is in the location at the timestep,
# and 0 if it is not. 

class mapf_problem:
    
    def __init__(self, width, height, barriers, start_states, goal_states):
        self.height = height
        self.width = width
        self.barriers = barriers
        self.start_states = start_states
        self.goal_states = goal_states
    
    def ilp_solve(self):
        num_agents = len(self.goal_states)
        times = [0]*num_agents
        for agent in range(num_agents):
            times[agent] = abs(self.goal_states[agent][0] - self.start_states[agent][0]) + abs(self.goal_states[agent][1] - self.start_states[agent][1])
        
        q = queue.Queue()
        q.put(times)
        while True:
            t = q.get()
            if self.ilp_solve_helper(t):
                return
            for agent in range(num_agents):
                new_times = t.copy()
                new_times[agent] += 1
                q.put(new_times)
            
    
    def ilp_solve_helper(self, end_times):
        solver = Model(sense=MINIMIZE)
        num_agents = len(self.goal_states)
        max_time = max(end_times)
                
        # Add goal constraints
        for agent in range(num_agents):
            vname = str(agent)+'-'+str(end_times[agent])+'-'+str(self.goal_states[agent][0])+'-'+str(self.goal_states[agent][1])
            v = solver.add_var(vname, var_type=BINARY)
            solver += v == 1            

        # Add start state constraints and variables.
        for agent, location in enumerate(self.start_states):
            # Require that the agent be in the start state at time 0
            v_name = str(agent)+'-'+'0'+'-'+str(location[0])+'-'+str(location[1])
            v1 = solver.var_by_name(v_name)
            if not v1:
                v1 = solver.add_var(v_name, var_type=BINARY)
            solver += v1 == 1 

        # Add variables and constraints for open spaces. If an open space is 1, then one of its proceeding variables must be 1, unless the agent is 
        # already in its goal state.
        for t in range(max_time):
            for x in range(self.width):
                for y in range(self.height):
                    for a in range(num_agents):
                        var_name = str(a)+'-'+str(t)+'-'+str(x)+'-'+str(y)
                        v1 = solver.var_by_name(var_name)
                        if t != end_times[a]:
                            expression1 = LinExpr()
                            if not v1:
                                v1 = solver.add_var(var_name, var_type=BINARY)
                            if x - 1 >= 0 and (x-1, y) not in self.barriers:
                                var_left_name = str(a)+'-'+str(t+1)+'-'+str(x-1)+'-'+str(y)
                                var_left = solver.var_by_name(var_left_name)
                                if not var_left:
                                    var_left = solver.add_var(var_left_name, var_type=BINARY)
                                expression1.add_term(var_left)
                            if x + 1 <= self.width - 1 and (x+1, y) not in self.barriers:
                                var_right_name = str(a)+'-'+str(t+1)+'-'+str(x+1)+'-'+str(y)
                                var_right = solver.var_by_name(var_right_name)
                                if not var_right:
                                    var_right = solver.add_var(var_right_name, var_type=BINARY)
                                expression1.add_term(var_right)  
                            if y - 1 >= 0 and (x, y-1) not in self.barriers:
                                var_up_name = str(a)+'-'+str(t+1)+'-'+str(x)+'-'+str(y-1)
                                var_up = solver.var_by_name(var_up_name)
                                if not var_up:
                                    var_up = solver.add_var(var_up_name, var_type=BINARY)
                                expression1.add_term(var_up)
                            if y + 1 <= self.height - 1 and (x, y+1) not in self.barriers:
                                var_down_name = str(a)+'-'+str(t+1)+'-'+str(x)+'-'+str(y+1)
                                var_down = solver.var_by_name(var_down_name)
                                if not var_down:
                                    var_down = solver.add_var(var_down_name, var_type=BINARY)
                                expression1.add_term(var_down) 
                            var_stay_name = str(a)+'-'+str(t+1)+'-'+str(x)+'-'+str(y)
                            var_stay = solver.var_by_name(var_stay_name)
                            if not var_stay:
                                var_stay = solver.add_var(name=var_stay_name, var_type=BINARY)
                            expression1.add_term(var_stay)
                            if expression1.expr:
                                solver += expression1 >= v1

        # Add constraints such that agents cannot collide. This includes vertex, goal and edge constraints.
        for a1 in range(num_agents):
            for a2 in range(num_agents):
                if a1 != a2:
                    for t in range(max_time+1):
                        for x in range(self.width):
                            for y in range(self.height):
                                if (x,y) not in self.barriers:
                                    # Vertex collisions.
                                    var_name1 = str(a1)+'-'+str(t)+'-'+str(x)+'-'+str(y)
                                    var_name2 = str(a2)+'-'+str(t)+'-'+str(x)+'-'+str(y)
                                    var1 = solver.var_by_name(var_name1)
                                    var2 = solver.var_by_name(var_name2)
                                    if not var1:
                                        var1 = solver.add_var(var_name1, var_type=BINARY)
                                    if not var2:
                                        var2 = solver.add_var(var_name2, var_type=BINARY)
                                    solver += var1 + var2 <= 1
        # Edge constraints.
        for a1 in range(num_agents):
            for a2 in range(num_agents):
                if a1 != a2:
                    for t in range(max_time+1):
                        for x1 in range(self.width):
                            for y1 in range(self.height):
                                for x2 in range(self.width):
                                    for y2 in range(self.height):
                                        if (x1, y1) not in self.barriers and (x2, y2) not in self.barriers and \
                                        ((abs(x1-x2) == 1 and y1 == y2) or (abs(y1-y2) == 1 and x1 == x2)):
                                            var_name1 = str(a1)+'-'+str(t)+'-'+str(x1)+'-'+str(y1)
                                            var_name2 = str(a2)+'-'+str(t)+'-'+str(x2)+'-'+str(y2)
                                            var_name3 = str(a1)+'-'+str(t+1)+'-'+str(x2)+'-'+str(y2)
                                            var_name4 = str(a2)+'-'+str(t+1)+'-'+str(x1)+'-'+str(y1)
                                            var1 = solver.var_by_name(var_name1)
                                            var2 = solver.var_by_name(var_name2)
                                            var3 = solver.var_by_name(var_name3)
                                            var4 = solver.var_by_name(var_name4)
                                            if not var1:
                                                var1 = solver.add_var(var_name1, var_type=BINARY)
                                            if not var2:
                                                var2 = solver.add_var(var_name2, var_type=BINARY)
                                            if not var3:
                                                var3 = solver.add_var(var_name3, var_type=BINARY)
                                            if not var4:
                                                var4 = solver.add_var(var_name4, var_type=BINARY)

                                            solver += var1 + var2 + var3 + var4 <= 3 
        
        # Goal constraints: an agent cannot be in another's goal state after that agent's end time. 
        for a1 in range(num_agents):
            for a2 in range(num_agents):
                if a1 != a2:
                    for time in range(end_times[a2], max_time+1):
                        vname1 = str(a1)+'-'+str(time)+'-'+str(self.goal_states[a2][0])+'-'+str(self.goal_states[a2][1])
                        v1 = solver.var_by_name(vname1)
                        if not v1:
                            v1 = solver.add_var(vname1, var_type=BINARY)
                        solver += v1 == 0
        
        # Add constraints such that an agent cannot be in two places at once.
        for agent in range(num_agents):
            for t in range(max_time+1):
                for x1 in range(self.width):
                    for y1 in range(self.height):
                        vname = str(agent)+'-'+str(t)+'-'+str(x1)+'-'+str(y1)
                        v1 = solver.var_by_name(vname)
                        if not v1:
                            v1 = solver.add_var(vname, var_type=BINARY)
                        for x2 in range(self.width):
                            for y2 in range(self.height):
                                if not (x1 == x2 and y1 == y2):
                                    vname = str(agent)+'-'+str(t)+'-'+str(x2)+'-'+str(y2)
                                    v2 = solver.var_by_name(vname)
                                    if not v2:
                                        v2 = solver.add_var(vname, var_type=BINARY)
                                    solver += v1 + v2 <= 1

        if solver.optimize() == OptimizationStatus.OPTIMAL:
            paths = [[None]*(max_time+1) for i in range(num_agents)]
            sum_costs = 0
            for v in solver.vars:
                if v.x == 1:
                    var = str(v).split('-')
                    paths[int(var[0])][int(var[1])] = (int(var[2]), int(var[3]))
            max_path = 0
            for p, path in enumerate(paths):
                for l, loc in enumerate(path):
                    if loc == None:
                        paths[p] = path[:l]
                        break
                        
            for a, p in enumerate(paths):
                print('Agent', a, 'path:', p)
                if len(p) > max_path:
                    max_path = len(p)-1
                sum_costs += len(p)-1
            print('Total time taken:', max_path)
            print('Sum of agent path costs:', sum_costs)
            print('Total number of constraints:', len(solver.constrs))
            print('Total number of variables:', len(solver.vars))
            print()
            return True
                           
        print('No Solutions Found for End Times:', end_times)
        return False