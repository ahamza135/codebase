from scipy.interpolate import Rbf

def rbf_interpolate(x, y, z, x_eval, y_eval,
                    function='multiquadric',
                    epsilon=1.0,
                    smoothing=0.0):
    rbf = Rbf(
        x, y, z,
        function=function,
        epsilon=epsilon,
        smooth=smoothing
    )
    return rbf(x_eval, y_eval)
