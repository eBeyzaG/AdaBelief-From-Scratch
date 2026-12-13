from math import sqrt
from numpy.random import rand, seed
from numpy import arange, asarray, meshgrid
from matplotlib import pyplot


def objective_function(x1, x2):
    # x1 ^ 2 + x2 ^ 2
    return x1 ** 2.0 + x2 ** 2.0

def derive_objective_function(x1, x2):
    # 2x1 + 2x2
    return asarray([x1 * 2.0,  x2 * 2.0]) 

def adaBelief(objective_function, derivative, 
            bounds, iteration_count, alpha,
            beta1, beta2, epsilon=1e-8):
    
    all_solutions = []

    #rastgele başlangıç noktası
    x = bounds[:, 0] + rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])

    #sabit başlngıç noktsı
    #x = asarray([ 0.47815939, -0.47691088])
    x = asarray([-0.29920785, -0.49935164])
    print(x)

    y_value = objective_function(x[0], x[1])

    m = [0.0] * bounds.shape[0]
    s = [0.0] * bounds.shape[0]

    for t in range(iteration_count):
        g = derivative(x[0], x[1])

        # denklemin tüm değişkenleri için
        for i in range(x.shape[0]):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g[i]
            #s(t)
            s[i] = beta2 * s[i] + (1.0 - beta2) * ((g[i] - m[i]) ** 2) + epsilon
            ## m şapka
            mhat = m[i] / (1.0 - beta1 ** (t + 1))
            # s şapka
            shat = s[i] / (1.0 - beta2 ** (t + 1))
            # adım sonucu
            x[i] = x[i] - (alpha * mhat) / (sqrt(shat) + epsilon)
        
        y_value = objective_function(x[0], x[1])
        all_solutions.append(x.copy())
        print("Iteration:", t, "x değerleri", x, "Değer", y_value)
    
    return all_solutions


bounds = asarray([[-1.0, 1.0], [-1.0, 1.0]])
iteration_count = 10000
alpha = 0.02
beta1 = 0.9
beta2 = 0.999
solutions = adaBelief(objective_function, derive_objective_function, bounds, iteration_count, alpha, beta1, beta2)


#grafik çizme
x_axis = arange(bounds[0][0], bounds[0][1], 0.1)
y_axis = arange(bounds[1][0], bounds[1][1], 0.1)

x, y = meshgrid(x_axis, y_axis)
fx_values = objective_function(x, y)

pyplot.contourf(x, y, fx_values, levels=50, cmap='jet')
sols = asarray(solutions)
pyplot.plot(sols[:,0], sols[:, 1], '.-', color='w')
pyplot.show()

