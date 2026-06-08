# Parameters

## Optical

- `epsilon_env`: dielectric function of the environment around the tip and sample. Air is usually modeled as `1`.
- `epsilon_sample`: complex dielectric function of the half-space sample.

## Tip

- `tip_radius`: radius of the sphere-tip PDM. Use the same length unit as `z` and `tapping_amplitude`.
- `epsilon_tip`: complex dielectric function of the tip material. For a metallic tip, start with a large negative real part and a finite loss term.
- `geometric_factor`: alpha scale factor for empirical corrections or model variants.

## Tapping

- `z_min`: minimum tip-sample gap during one tapping period.
- `amplitude`: half-amplitude parameter of the cosine trajectory. With the current definition, the maximum gap is `z_min + 2*amplitude`.
- `orders`: harmonic orders to demodulate, for example `(1, 2, 3, 4)`.
- `num_time_samples`: number of samples used to discretize one tapping period.

## PDM

- `beta`: quasi-static half-space coupling factor.

```text
beta = (epsilon_sample - epsilon_env) / (epsilon_sample + epsilon_env)
```
