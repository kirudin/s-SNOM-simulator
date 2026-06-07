# Parameters

## Optical

- `epsilon_env`: tip과 sample 주변 환경의 유전율입니다. 공기 중 계산은 보통 `1`로 둡니다.
- `epsilon_sample`: half-space sample의 복소 유전율입니다.

## Tip

- `tip_radius`: sphere-tip PDM의 반지름입니다. `z`, `tapping_amplitude`와 같은 길이 단위를 써야 합니다.
- `epsilon_tip`: tip material의 복소 유전율입니다. 금속 tip이면 큰 음의 실수부와 손실항을 갖는 값으로 시작할 수 있습니다.
- `geometric_factor`: 실험적 보정이나 모델 변형을 위한 alpha scale factor입니다.

## Tapping

- `z_min`: tapping 한 주기에서의 최소 tip-sample gap입니다.
- `amplitude`: cosine trajectory의 반진폭 파라미터입니다. 현재 정의에서는 최대 gap이 `z_min + 2*amplitude`입니다.
- `orders`: demodulation할 harmonic order입니다. 예: `(1, 2, 3, 4)`.
- `num_time_samples`: tapping 한 주기를 샘플링하는 점 개수입니다.

## PDM

- `beta`: quasi-static half-space coupling factor입니다.

```text
beta = (epsilon_sample - epsilon_env) / (epsilon_sample + epsilon_env)
```
