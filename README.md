# Cost-detectability_example
This respository contains the Python code, the requirements and the figure associated order to perform the numerical example presented in the paper 'On the construction of cost-detectability functions in optimal control'

Code reproducing the numerical example (Section IV-B, Fig. 1) of A. Benchebba, R. Postoyan, V. Andrieu, D. Astolfi *On the construction of cost-detectability functions in optimal control*, 2026.

Example
Recurrent neural network with one hidden layer:
    x(k+1) = A x(k) + B u(k) + G tanh(K x(k)),   y(k) = C x(k),
with `A = [[1.2, 0], [0.5, 0.8]]`, `B = (1, 0)`, `G = (0, 0.4)`, `K = (1, -1)`, `C = (1, 0)`, stage cost `l(x, u) = y^2 + u^2` and attractor `{0}`.

The script `rnn_nonoptimal_inputs.py`: certifies cost-detectability with `W(x) = |x|^2` using the LMIs of Proposition 3(c) (`P = I`, `L = (0.55, 0.5)`), and checks the dissipation inequality on random samples. 

It computes `V*(x) = p x1^2` and the set `U_eta(x) = {theta x1 : theta in [-1.554, -0.357]}` of inputs satisfying the relaxed dynamic programming inequality with `eta = 0.5`.

It simulates 1000 solutions with inputs drawn at random in `U_eta(x(k))` and checks the strict decrease `Y(x(k+1)) - Y(x(k)) <= -mu c_T |x(k)|^2` of `Y = V* + mu W`, `mu = eta / C_W`. 

Finally, it saves the figure `fig_nonoptimal.pdf`. The produced document is available in the repository as fig_nonoptimal.pdf
