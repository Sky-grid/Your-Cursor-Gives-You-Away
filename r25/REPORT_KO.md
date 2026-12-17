# 데스크톱 실행 결과

네 모델의 평균 중 최댓값을 매 재표집에서 다시 선택했다. 각 비교는 왼쪽에서 오른쪽을 뺀 값이다.
공동 1위는 분할 배점했다. 구간은 학습 모형과 등록 자료를 고정한 참가자 5,000회 쌍체 재표집의 95% 백분위 구간이다.
공통으로 사용 가능한 이동은 84,752개 중 84,587개다.

## 1. 기존 방식의 R₂₅

|조건|프로토콜|모델|R₂₅ % [95% 구간]|
|---|---|---|---:|
|raw|within|neural|82.67 [80.54, 84.78]|
|raw|cross|neural|39.08 [36.18, 41.98]|
|down4|within|neural|28.77 [26.32, 31.25]|
|down4|cross|lda|7.06 [5.76, 8.44]|
|down1|within|lda|13.04 [11.44, 14.82]|
|down1|cross|lda|4.12 [3.10, 5.27]|
|uniform|within|lda|9.82 [8.27, 11.48]|
|uniform|cross|lda|3.44 [2.65, 4.30]|
|k2|within|neural|31.57 [29.15, 34.04]|
|k2|cross|lda|5.69 [4.54, 6.92]|
|original|within|fcn|71.18 [68.37, 73.82]|
|original|cross|fcn|25.19 [22.47, 27.98]|

## 2. LDA 표준화 범위

|조건|프로토콜|대상|비교|변화 %p [95% 구간]|
|---|---|---|---|---:|
|raw|within|lda|development − legacy|+0.01 [-0.16, 0.18]|
|raw|within|R25|development − legacy|+0.00 [0.00, 0.00]|
|raw|within|lda|gallery − legacy|+0.02 [-0.17, 0.21]|
|raw|within|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|raw|within|lda|gallery − development|+0.01 [-0.21, 0.23]|
|raw|within|R25|gallery − development|+0.00 [0.00, 0.00]|
|raw|cross|lda|development − legacy|-0.17 [-0.49, 0.15]|
|raw|cross|R25|development − legacy|+0.00 [0.00, 0.00]|
|raw|cross|lda|gallery − legacy|-6.87 [-8.53, -5.19]|
|raw|cross|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|raw|cross|lda|development_source − legacy|-6.86 [-8.52, -5.17]|
|raw|cross|R25|development_source − legacy|+0.00 [0.00, 0.00]|
|raw|cross|lda|gallery − development_source|-0.01 [-0.14, 0.12]|
|raw|cross|R25|gallery − development_source|+0.00 [0.00, 0.00]|
|down4|within|lda|development − legacy|+0.01 [-0.16, 0.18]|
|down4|within|R25|development − legacy|+0.00 [0.00, 0.00]|
|down4|within|lda|gallery − legacy|+0.04 [-0.16, 0.23]|
|down4|within|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|down4|within|lda|gallery − development|+0.03 [-0.23, 0.28]|
|down4|within|R25|gallery − development|+0.00 [0.00, 0.00]|
|down4|cross|lda|development − legacy|+0.00 [-0.28, 0.28]|
|down4|cross|R25|development − legacy|+0.00 [-0.28, 0.28]|
|down4|cross|lda|gallery − legacy|-3.15 [-4.34, -1.99]|
|down4|cross|R25|gallery − legacy|-2.64 [-3.87, -1.30]|
|down4|cross|lda|development_source − legacy|-3.06 [-4.25, -1.91]|
|down4|cross|R25|development_source − legacy|-2.64 [-3.85, -1.30]|
|down4|cross|lda|gallery − development_source|-0.08 [-0.17, -0.01]|
|down4|cross|R25|gallery − development_source|+0.00 [-0.11, 0.00]|
|down1|within|lda|development − legacy|+0.03 [-0.13, 0.17]|
|down1|within|R25|development − legacy|+0.03 [-0.13, 0.17]|
|down1|within|lda|gallery − legacy|-0.10 [-0.27, 0.07]|
|down1|within|R25|gallery − legacy|-0.10 [-0.27, 0.07]|
|down1|within|lda|gallery − development|-0.12 [-0.32, 0.08]|
|down1|within|R25|gallery − development|-0.12 [-0.32, 0.08]|
|down1|cross|lda|development − legacy|+0.08 [-0.11, 0.27]|
|down1|cross|R25|development − legacy|+0.08 [-0.11, 0.27]|
|down1|cross|lda|gallery − legacy|-1.63 [-2.41, -0.86]|
|down1|cross|R25|gallery − legacy|-1.63 [-2.35, -0.86]|
|down1|cross|lda|development_source − legacy|-1.66 [-2.42, -0.91]|
|down1|cross|R25|development_source − legacy|-1.66 [-2.36, -0.91]|
|down1|cross|lda|gallery − development_source|+0.02 [-0.06, 0.11]|
|down1|cross|R25|gallery − development_source|+0.02 [-0.06, 0.11]|
|uniform|within|lda|development − legacy|-0.06 [-0.28, 0.15]|
|uniform|within|R25|development − legacy|-0.06 [-0.28, 0.15]|
|uniform|within|lda|gallery − legacy|-0.05 [-0.28, 0.16]|
|uniform|within|R25|gallery − legacy|-0.05 [-0.28, 0.16]|
|uniform|within|lda|gallery − development|+0.02 [-0.28, 0.29]|
|uniform|within|R25|gallery − development|+0.02 [-0.28, 0.29]|
|uniform|cross|lda|development − legacy|+0.37 [0.01, 0.74]|
|uniform|cross|R25|development − legacy|+0.37 [0.01, 0.74]|
|uniform|cross|lda|gallery − legacy|-1.05 [-1.89, -0.18]|
|uniform|cross|R25|gallery − legacy|-1.05 [-1.89, -0.18]|
|uniform|cross|lda|development_source − legacy|-1.06 [-1.89, -0.20]|
|uniform|cross|R25|development_source − legacy|-1.06 [-1.89, -0.20]|
|uniform|cross|lda|gallery − development_source|+0.01 [-0.12, 0.17]|
|uniform|cross|R25|gallery − development_source|+0.01 [-0.12, 0.17]|
|k2|within|lda|development − legacy|-0.09 [-0.28, 0.09]|
|k2|within|R25|development − legacy|+0.00 [0.00, 0.00]|
|k2|within|lda|gallery − legacy|+0.11 [-0.08, 0.31]|
|k2|within|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|k2|within|lda|gallery − development|+0.20 [-0.05, 0.46]|
|k2|within|R25|gallery − development|+0.00 [0.00, 0.00]|
|k2|cross|lda|development − legacy|+0.13 [-0.07, 0.33]|
|k2|cross|R25|development − legacy|+0.13 [-0.07, 0.33]|
|k2|cross|lda|gallery − legacy|-2.50 [-3.51, -1.47]|
|k2|cross|R25|gallery − legacy|-1.52 [-2.76, -0.22]|
|k2|cross|lda|development_source − legacy|-2.41 [-3.44, -1.38]|
|k2|cross|R25|development_source − legacy|-1.52 [-2.74, -0.22]|
|k2|cross|lda|gallery − development_source|-0.09 [-0.20, 0.01]|
|k2|cross|R25|gallery − development_source|+0.00 [0.00, 0.00]|
|original|within|lda|development − legacy|+0.08 [-0.16, 0.33]|
|original|within|R25|development − legacy|+0.00 [0.00, 0.00]|
|original|within|lda|gallery − legacy|+0.10 [-0.18, 0.39]|
|original|within|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|original|within|lda|gallery − development|+0.02 [-0.29, 0.33]|
|original|within|R25|gallery − development|+0.00 [0.00, 0.00]|
|original|cross|lda|development − legacy|-0.04 [-0.35, 0.26]|
|original|cross|R25|development − legacy|+0.00 [0.00, 0.00]|
|original|cross|lda|gallery − legacy|-1.45 [-2.40, -0.49]|
|original|cross|R25|gallery − legacy|+0.00 [0.00, 0.00]|
|original|cross|lda|development_source − legacy|-1.47 [-2.43, -0.51]|
|original|cross|R25|development_source − legacy|+0.00 [0.00, 0.00]|
|original|cross|lda|gallery − development_source|+0.02 [-0.08, 0.11]|
|original|cross|R25|gallery − development_source|+0.00 [0.00, 0.00]|

## 3. 과제 간 프로브 통일

|조건|프로토콜|대상|비교|변화 %p [95% 구간]|
|---|---|---|---|---:|
|raw|cross|R25|same_split_blocks − legacy|+0.12 [-0.15, 0.40]|
|raw|cross|R25|same_pooled_blocks − legacy|+1.25 [0.46, 2.03]|
|raw|cross|R25|same_pooled_blocks − same_split_blocks|+1.13 [0.32, 1.94]|
|down4|cross|R25|same_split_blocks − legacy|-0.00 [-0.02, 0.02]|
|down4|cross|R25|same_pooled_blocks − legacy|+0.53 [-0.04, 1.10]|
|down4|cross|R25|same_pooled_blocks − same_split_blocks|+0.53 [-0.04, 1.10]|
|down1|cross|R25|same_split_blocks − legacy|+0.01 [-0.04, 0.08]|
|down1|cross|R25|same_pooled_blocks − legacy|+0.47 [-0.05, 1.00]|
|down1|cross|R25|same_pooled_blocks − same_split_blocks|+0.46 [-0.06, 0.98]|
|uniform|cross|R25|same_split_blocks − legacy|+0.02 [-0.01, 0.08]|
|uniform|cross|R25|same_pooled_blocks − legacy|+0.29 [-0.22, 0.80]|
|uniform|cross|R25|same_pooled_blocks − same_split_blocks|+0.26 [-0.25, 0.78]|
|k2|cross|R25|same_split_blocks − legacy|+0.01 [0.00, 0.03]|
|k2|cross|R25|same_pooled_blocks − legacy|+0.12 [-0.30, 0.54]|
|k2|cross|R25|same_pooled_blocks − same_split_blocks|+0.10 [-0.31, 0.53]|
|original|cross|R25|same_split_blocks − legacy|-0.37 [-1.05, 0.28]|
|original|cross|R25|same_pooled_blocks − legacy|-0.03 [-0.16, 0.08]|
|original|cross|R25|same_pooled_blocks − same_split_blocks|+0.34 [-0.32, 1.03]|

## 4. 4 Hz와 K=2의 R₂₅ 차이

|방식|프로토콜|4 Hz − K=2 %p [95% 구간]|
|---|---|---:|
|legacy|within|-2.79 [-4.80, -0.82]|
|development|within|-2.79 [-4.80, -0.82]|
|gallery|within|-2.79 [-4.80, -0.82]|
|legacy|cross|+1.37 [0.23, 2.47]|
|development|cross|+1.24 [0.13, 2.34]|
|gallery|cross|+0.25 [-0.53, 1.09]|
|development_source|cross|+0.25 [-0.52, 1.09]|
|same_split_blocks|cross|+1.36 [0.21, 2.46]|
|same_pooled_blocks|cross|+1.79 [0.64, 2.94]|

legacy 대비 공통 프로브 차이에는 적격성, 추출과 등록 구성이 함께 바뀐 영향이 포함된다.
두 공통 방식은 동일 후보와 등록 이동에서 블록 구성 규칙을 달리한다. 구간은 각각의 탐색적 비교에 해당한다.
나머지 15개 원고 조건은 이 표의 새 결과에 포함하지 않았다.
