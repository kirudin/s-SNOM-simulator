# Equations

## Half-Space Coupling

```text
beta = (eps_sample - eps_env) / (eps_sample + eps_env)
```

## Bare Tip Polarizability

```text
alpha0 = 4*pi*a^3 * (eps_tip - eps_env) / (eps_tip + 2*eps_env)
```

where `a` is the sphere radius.

## PDM Effective Polarizability

```text
alpha_eff(z) = alpha0 * (1 + beta) / (1 - alpha0*beta/(16*pi*(a + z)^3))
```

This is a compact quasi-static PDM form in relative units. Raw amplitudes depend on the chosen convention, so practical comparisons should use harmonic ratios or reference normalization.

## FDM Effective Polarizability

The first FDM implementation uses a conducting spheroidal tip and the charge-averaged multilayer response:

```text
alpha_eff(z) proportional to 1 + f0(z)*beta_bar(z)/(2*(1 - f1(z)*beta_bar(z)))
```

where

```text
beta_bar(z_a) = integral beta(q)*q*exp(-2*q*z_a) dq / integral q*exp(-2*q*z_a) dq
```

`beta(q)` is the quasi-static stack reflection coefficient. The app evaluates this integral with Gauss-Laguerre quadrature after the substitution `u = 2*q*z_a`.

## Fourier Demodulation

```text
s_n = mean(signal(t) * exp(-i*n*t))
```

The tapping trajectory is currently:

```text
z(t) = z_min + A * (1 + cos(t + phase))
```
