import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter
import matplotlib.pyplot as plt

class MultiObjectiveCatalystProblem(Problem):
    def __init__(self, learner, parameter_ranges, scr_type='Methanol-SCR'):
        self.learner = learner
        self.param_names = list(parameter_ranges.keys())
        self.scr_type = scr_type

        xl = np.array([v[0] for v in parameter_ranges.values()])
        xu = np.array([v[1] for v in parameter_ranges.values()])

        super().__init__(n_var=len(self.param_names),
                         n_obj=3,
                         n_constr=0,
                         xl=xl,
                         xu=xu)

    def _evaluate(self, x, out, *args, **kwargs):
        predictions = []
        params_list = []
        for i in range(x.shape[0]):
            params_dict = dict(zip(self.param_names, x[i]))
            params_dict['scr_type'] = self.scr_type
            prediction_curve = self.learner.predict(params_dict, n_predictions=1)
            predictions.append(prediction_curve)
            params_list.append(params_dict)

        objectives = np.array([self._calculate_objectives(p, params_list[i]) for i, p in enumerate(predictions)])
        out["F"] = objectives

    def _calculate_objectives(self, pred_curve, params_dict):
        max_conversion = np.max(pred_curve[:, 1]) if pred_curve.size > 0 else 0
        obj1 = -max_conversion

        temps = pred_curve[:, 0]
        convs = pred_curve[:, 1]
        t90_temps = temps[convs >= 90]
        t90_window = t90_temps.max() - t90_temps.min() if len(t90_temps) > 1 else 0
        obj2 = -t90_window

        cost = 0.0
        if 'Calcination Temp (°C)' in params_dict:
            cost += float(params_dict['Calcination Temp (°C)']) / 1000.0
        if 'Aging Time (h)' in params_dict:
            cost += float(params_dict['Aging Time (h)']) / 10.0
        if 'Surface Area (m²/g)' in params_dict:
            sa = float(params_dict['Surface Area (m²/g)'])
            cost += max(0.0, (sa - 300.0)) / 600.0
        obj3 = cost

        return [obj1, obj2, obj3]

def run_nsga2_optimization(learner, parameter_ranges, scr_type, output_dir, n_gen=100, pop_size=50):
    problem = MultiObjectiveCatalystProblem(learner, parameter_ranges, scr_type)

    algorithm = NSGA2(pop_size=pop_size)

    res = minimize(problem,
                   algorithm,
                   ('n_gen', n_gen),
                   seed=1,
                   verbose=True)

    pareto_front_params = res.X
    pareto_front_objectives = res.F

    np.savetxt(f"{output_dir}/pareto_front_params.txt", pareto_front_params)
    np.savetxt(f"{output_dir}/pareto_front_objectives.txt", pareto_front_objectives)
    
    plot = Scatter(title="Pareto Front")
    plot.add(res.F, s=30, facecolors='none', edgecolors='r')
    plot.save(f"{output_dir}/pareto_front.png")
    plt.close()

    print("NSGA-II optimization finished.")
    print(f"Pareto front results saved in {output_dir}")

    return res 