# Multi-Horizon Conformal Prediction for Indoor Farm Relative Humidity Forecasting: A Comparative Empirical Analysis of Temporal Miscalibration, Directional Miscoverage, and Interval Adaptivity under Abrupt Humidity Transitions

![Zenodo DOI 발급 전](assets/doi.svg) [![인용 정보 CFF](assets/cite.svg)](CITATION.cff)

**SeungMin Lee** &nbsp; <a href="https://orcid.org/0009-0004-3054-4196"><img align="middle" src="assets/orcid.svg" alt="ORCID 0009-0004-3054-4196"></a> <a href="https://scholar.google.com/citations?user=TU0-UfQAAAAJ&amp;hl=ko"><img align="middle" src="assets/scholar.svg" alt="Google Scholar"></a> <a href="mailto:lsngmin@naver.com"><img align="middle" src="assets/email.svg" alt="Email SeungMin Lee"></a><br>
Department of Smart City, Catholic Kwandong University, Republic of Korea<br>
*Project work in food technology and smart farming*

[![Mendeley Data 원본 데이터](assets/dataset.svg)](https://doi.org/10.17632/rmvgvkg8vn.1) [![예측구간 비교 코드](assets/intervals.svg)](run_intervals.py) [![전체 실험 결과 CSV](assets/results.svg)](results/) [![전체 그림 SVG 및 PDF](assets/figures.svg)](figures/) [![코드 MIT](assets/license.svg)](LICENSE-MIT) [![연구 자료 CC BY 4.0](assets/research-license.svg)](LICENSE-CC-BY-4.0)

## Research Objective

본 연구에서는 기존 등각예측 기법인 Split CP와 ResCP를 비교하여 어떠한 상황에서 예측구간이 실제 관측값을 포함하지 못하는지, 두 기법의 성능 차이가 언제부터 나타나는지 살펴봅니다. 또한 최근 예측 오차를 반영하는 효과와 과거 오차의 유사도에 따른 가중치 부여 효과를 구분하기 위해 Rolling CP를 함께 비교합니다.

Split CP는 보정 기간에 정한 예측구간의 폭을 그대로 사용합니다. 급격한 변화로 예측 오차가 커질 때 실제 관측값이 예측구간을 얼마나 자주, 얼마나 크게 벗어나는지 확인합니다.

ResCP는 Split CP와 달리 예측할 때마다 예측구간을 새로 정합니다. 이때 예측 오차의 흐름이 최근과 비슷했던 과거 시점을 찾아 당시 예측에서 발생한 오차에 더 큰 가중치를 부여합니다. 이 방식이 구간 폭을 고정하는 Split CP의 한계를 얼마나 보완하는지 살펴봅니다.

Rolling CP는 ResCP와 달리 최근에 확인된 예측 오차에 동일한 가중치를 부여하여 예측구간을 조정합니다. 해당 기법을 추가로 비교하여 최근 예측 오차를 반영하는 것만으로도 Split CP의 한계를 얼마나 보완할 수 있는지 살펴보고, 유사도에 따른 가중치 부여가 예측구간 형성에 어떠한 영향을 미치는지 확인합니다.

스마트팜 환경 예측의 신뢰성 향상에 기여하고자 실내농장에서 수집한 상대습도 데이터를 활용하여, 급격한 환경 변화에서 각 기법이 보이는 한계와 그 원인을 분석합니다.

## 연구 흐름

![상대습도 측정부터 세 방법의 예측구간 비교까지](figures/fig01_workflow.svg)

**Fig. 1. 상대습도 예측과 등각예측 기법의 비교 과정** &nbsp; <a href="figures/fig01_workflow.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 1 PDF"></a>

세 보정 기법 아래의 막대 높이는 각 기법이 과거 오차에 부여하는 상대적인 가중치를 예시로 보여줍니다.

세 보정 기법 모두 SVR 모델의 예측 오차를 사용합니다. 본 연구에서는 입력 변수의 구성에 따른 영향을 최소화하고 보정 기법에 따른 차이를 확인하기 위해 단변량 시계열 예측을 수행했습니다. 실제 관측값과 SVR 예측값의 차이로 잔차를 산정하고, 이를 바탕으로 각 보정 기법에 따라 예측구간을 산출합니다.

**Table 1. 등각예측 기법별 보정 방식** &nbsp; <a href="tables/table01_calibration.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 1 PDF"></a>

![등각예측 기법별 보정 방식](tables/table01_calibration.ko.svg)

네 번의 재배 주기에서 과거 입력 길이와 예측 시간을 각각 네 가지로 설정하고 세 가지 보정 기법을 적용해 총 192개 조건에서 비교했습니다.

## 데이터

본 연구에서는 Pompeo 연구팀이 2023년에 공개한 실내 상추 재배 데이터를 사용했습니다. 단변량 시계열 예측을 수행하기 위해 네 번의 재배 주기 T1, T2, T3, T4에서 상대습도 항목인 `hum_upper`만 사용했습니다.

원본 데이터는 약 10초 간격으로 측정되어 10분 동안 약 60개의 측정값이 기록됩니다. 일부 구간에서 측정 기록이 누락되어 예상 측정 횟수의 절반인 30회 이상 기록된 경우에만 해당 10분간의 평균을 산출했습니다. 측정값이 30개 미만인 구간은 결측 처리했습니다.

![재배 주기별 상대습도 추이](figures/fig02_humidity.svg)

**Fig. 2. 재배 주기별 상대습도 추이** &nbsp; <a href="figures/fig02_humidity.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 2 PDF"></a>

그림은 재배 주기별로 상대습도의 변화를 보여줍니다. 각 주기의 8일을 학습, 보정, 평가 기간으로 나누고 처음 4일은 학습에, 다음 2일은 보정에, 마지막 2일은 평가에 사용했습니다.

> 네 주기 모두 하루 중 짧은 시간에 습도가 크게 떨어지는 모습을 볼 수 있습니다. 하락 원인을 파악하더라도 모델이 하락 시점과 폭을 충분히 학습하지 못하면 이 짧은 구간에서 발생한 오차가 전체 예측 오차의 큰 비중을 차지할 수 있습니다. 작물의 생육에 어떤 영향을 미치는지도 살펴볼 필요가 있습니다.
>
> 등각예측에서는 과거 예측 오차를 바탕으로 예측구간을 산출하므로 급격한 환경 변화가 발생할 경우 실제 관측값이 예측구간을 벗어날 수 있습니다. 이때 각 보정 기법이 급격한 변화로 발생한 예측 오차를 얼마나 빠르게 반영하는지 살펴볼 필요가 있습니다.

각 재배 주기에서 상대습도의 10분 평균이 결측 없이 이어진 최장 기간을 확인했습니다. 네 주기 중 이 기간이 가장 짧았던 T2에서는 8일 23시간 30분 동안 기록이 이어졌습니다. 이에 따라 네 주기 모두 하루 단위로 비교할 수 있도록 분석 기간을 8일로 정했습니다. 각 주기에서 자정부터 8일간 결측이 없는 날짜 중 가장 이른 날을 분석 시작일로 정했습니다.

각 재배 주기의 8일을 학습, 보정, 평가 기간으로 나누고 비율은 2:1:1로 설정했습니다.

**Table 2. 학습, 보정 및 평가 데이터 구성** &nbsp; <a href="tables/table02_data_split.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 2 PDF"></a> <a href="tables/table02_data_split.csv"><img align="middle" src="assets/csv.svg" alt="Table 2 CSV"></a>

![학습, 보정 및 평가 데이터 구성](tables/table02_data_split.ko.svg)

처음 4일 동안 다섯 후보 모델을 학습하고 검증한 뒤, 검증 결과를 바탕으로 기본 예측 모델을 선정했습니다. 다음 2일 동안은 실제 관측값에서 선정된 모델의 예측값을 빼서 예측구간 보정에 사용할 잔차를 구했습니다. 마지막 2일 동안은 기본 모델의 예측 성능과 세 가지 등각예측 기법의 예측구간 성능을 평가했습니다. 각 재배 주기에서 모델을 따로 학습하고 해당 주기의 데이터로 보정과 평가를 수행했습니다.

과거 2시간의 상대습도를 입력으로 사용하려면 10분 평균값이 12개 필요합니다. 따라서 각 재배 주기의 처음 11개 시점은 예측에서 제외했습니다. 또한 2시간 뒤의 실제 관측값을 각 기간 안에서 확인할 수 있도록 학습, 보정, 평가 기간의 마지막 12개 시점을 각각 제외했습니다. 이를 통해 입력 길이와 예측 시간에 관계없이 같은 시각에 내놓은 예측을 비교했습니다.

## 실험 설정

### SVR 선정 근거

재배 주기별로 학습에 사용할 수 있는 데이터가 4일분으로 제한되어 있어, 이 기간 안에 학습과 검증을 수행할 수 있는 Ridge, KNN, SVR, ExtraTrees, LightGBM을 후보 모델로 선정했습니다. 모델 선정에는 이 4일간의 데이터만 사용했습니다. 다섯 모델 모두 처음 이틀로 학습해 3일차를 예측하고, 학습 기간을 사흘로 늘려 4일차를 예측했습니다. 각 모델의 매개변수는 두 차례 검증에서 그대로 유지했습니다.

다섯 모델의 예측 성능을 평균 절대오차 MAE와 평균제곱오차의 제곱근 RMSE로 평가했습니다. RMSE는 오차를 제곱한 뒤 평균을 구하므로 일부 시점의 큰 오차가 모델 순위에 미치는 영향이 큽니다. 본 연구에서는 전체 검증 시점에서 습도 예측이 평균적으로 얼마나 빗나갔는지를 기준으로 모델을 선정하고자 MAE를 사용했습니다. 습도가 급격히 변할 때는 각 보정 기법이 예측구간을 어떻게 조정하는지 살펴봤습니다.

**Table 3(a). 재배 주기별 학습 및 검증 표본 구성** &nbsp; <a href="tables/table03_validation.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 3(a) PDF"></a> <a href="tables/table03_validation.csv"><img align="middle" src="assets/csv.svg" alt="Table 3(a) CSV"></a>

![재배 주기별 학습 및 검증 표본 구성](tables/table03_validation.ko.svg)

Table 3(a)은 Table 2의 재배 주기별 학습 표본 553개가 각 검증에서 어떻게 사용됐는지 보여줍니다. 1차 검증에서는 265개로 학습하고 3일차의 132개로 검증했습니다. 2차 검증에서는 3일차까지 포함한 409개로 학습하고 4일차의 132개로 검증했습니다.

각 검증에서도 Table 2와 같은 기준을 적용했습니다. 검증일 전날 22시 10분부터 자정까지 10분 간격으로 나눈 12개 시점은 2시간 뒤의 관측값이 검증일에 속하므로 해당 검증의 학습 표본에서 제외했습니다. 이 12개는 Table 2의 학습 표본 553개에 포함되며, 최종 학습에는 모두 사용했습니다. 1차 검증에서는 4일차에 관측값을 확인하는 144개도 사용하지 않았습니다.

각 검증일에는 00시 10분부터 22시까지 10분 간격으로 총 132회 예측했습니다.

**Table 3(b). 후보 모델별 주요 하이퍼파라미터와 입력 데이터 표준화 여부** &nbsp; <a href="tables/table03_hyperparameters.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 3(b) PDF"></a> <a href="tables/table03_hyperparameters.csv"><img align="middle" src="assets/csv.svg" alt="Table 3(b) CSV"></a>

![후보 모델별 주요 하이퍼파라미터와 입력 데이터 표준화 여부](tables/table03_hyperparameters.ko.svg)

각 후보 모델의 하이퍼파라미터는 Table 3(b)와 같이 설정했으며, 모든 실험 조건에서 동일하게 유지했습니다. Ridge와 SVR은 학습 데이터의 평균과 표준편차를 이용하여 입력 데이터를 표준화했습니다.

![검증 기간별 다섯 모델의 예측 오차](figures/fig03_models.svg)

**Fig. 3. 검증 기간별 다섯 모델의 예측 오차** &nbsp; <a href="figures/fig03_models.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 3 PDF"></a> <a href="results/model_selection.csv"><img align="middle" src="assets/csv.svg" alt="그림 3 수치 CSV"></a>

그림 3(a)와 3(b)는 각각 1차 검증과 2차 검증에서 다섯 가지 후보 모델의 MAE와 RMSE를 비교한 결과입니다. 초록색 마름모는 각 지표에서 오차가 가장 작은 모델을 나타냅니다. 가로축의 범위는 그래프마다 다르며 단위는 퍼센트포인트입니다.

두 차례의 검증에서 모두 SVR의 MAE가 가장 낮았으며, RMSE는 1차 검증에서 KNN이, 2차 검증에서 SVR이 가장 낮았습니다.

두 차례의 검증 결과를 종합했을 때 총 64개의 실험 조건 중 48개에서 SVR의 MAE가 가장 낮았습니다. 다만 10분 뒤의 상대습도 예측에서는 Ridge의 평균 MAE가 가장 낮았으며, 전체 검증 데이터의 RMSE는 LightGBM이 가장 낮았습니다.

재배 주기별로 비교했을 때 T1, T2, T4에서는 SVR의 평균 MAE가 가장 낮았으나, **T3에서는 다섯 가지 후보 모델 중 가장 높았습니다.**

> 특정 재배 주기가 모델 선정에 미치는 영향을 확인하고자 [재배 주기를 하나씩 제외하고 평균 MAE를 다시 계산했습니다](results/validation_sensitivity.csv). 1차 검증에서는 T1 또는 T4를 제외했을 때 KNN의 MAE가 가장 낮았으나, 두 차례의 검증 결과를 종합하면 네 경우 모두 SVR의 MAE가 가장 낮았습니다.

본 연구에서는 전체 평균 MAE가 가장 낮은 SVR을 기본 예측 모델로 선정했습니다. 일부 실험 조건에서는 다른 모델의 예측 성능이 우수했으나, 예측 모델에 따른 성능 차이가 보정 기법의 비교에 미치는 영향을 줄이고자 모든 실험 조건에 SVR을 적용했습니다.

### 실험 조건과 평가 지표

선정된 SVR은 Table 3(b)의 설정을 유지한 채 각 재배 주기의 학습 표본 553개를 모두 사용하여 입력 길이와 예측 시간의 조합별로 재학습했습니다.

최종 평가에서는 각 재배 주기의 평가 표본 276개를 사용했습니다. SVR의 예측 성능은 모델 선정 과정과 마찬가지로 MAE와 RMSE로 평가했습니다. 나머지 네 가지 후보 모델은 학습 및 검증에만 사용했습니다.

**Table 4. 상대습도 예측 실험 설정** &nbsp; <a href="tables/table04_settings.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 4 PDF"></a> <a href="tables/table04_settings.csv"><img align="middle" src="assets/csv.svg" alt="Table 4 CSV"></a>

![상대습도 예측 실험 설정](tables/table04_settings.ko.svg)

본 연구에서는 과거 데이터의 입력 길이와 예측 시간에 따른 각 보정 기법의 성능 변화를 확인하기 위해 입력 길이와 예측 시간을 각각 10분, 30분, 1시간, 2시간으로 설정했습니다.

입력 길이에 따라 과거 데이터가 예측 성능에 미치는 영향을 살펴보고, 예측 시간이 길어짐에 따라 실제 관측값을 확인하기까지 발생하는 시간 차이가 각 보정 기법의 예측구간 산출에 어떠한 영향을 미치는지 확인합니다.

각 재배 주기에서 4가지 입력 길이와 4가지 예측 시간을 조합하여 총 16개의 실험 조건을 구성했습니다. 네 재배 주기에서 구성한 64개 조건에 세 가지 보정 기법을 각각 적용하여 총 192개 조건을 비교했습니다.

**Table 5. 예측구간 평가 지표** &nbsp; <a href="tables/table05_metrics.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 5 PDF"></a>

![예측구간 평가 지표](tables/table05_metrics.ko.svg)

각 실험 조건의 평가 표본 수는 $N=276$입니다. $i$번째 예측의 실제 관측값을 $y_i$, 예측구간의 하한과 상한을 각각 $L_i$, $U_i$로 나타냈습니다.

**포함률 PICP**는 전체 예측 중 실제 관측값이 예측구간에 포함된 비율입니다. 수식에서 지시함수는 실제 관측값이 하한과 상한 사이에 있거나 두 경계 중 하나와 같으면 1, 그 외에는 0입니다.

```math
\mathrm{PICP}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{L_i\le y_i\le U_i\}
```

**평균 구간 폭 MPIW**는 각 예측구간의 상한에서 하한을 뺀 값을 평균한 것입니다. 예를 들어 예측구간이 60%에서 65%라면 폭은 5%p입니다.

```math
\mathrm{MPIW}=\frac{1}{N}\sum_{i=1}^{N}(U_i-L_i)
```

**Winkler 점수**는 예측구간의 폭과 실제 관측값이 구간을 벗어난 거리를 함께 평가하는 지표입니다. 실제 관측값이 구간 안에 있으면 구간 폭이 그대로 점수가 됩니다. 본 연구에서는 목표 포함률을 90%로 설정했으므로 실제 관측값이 구간을 벗어나면 가까운 쪽 경계까지의 거리에 20을 곱해 구간 폭에 더했습니다. 각 실험의 Winkler 점수는 276개 시점의 점수를 평균해 산출했습니다.

```math
\begin{aligned}
W_i &= (U_i-L_i)+20\max\{L_i-y_i,\;0,\;y_i-U_i\} \\
\overline{W} &= \frac{1}{N}\sum_{i=1}^{N} W_i
\end{aligned}
```

각 보정 기법의 전체 성능은 64개 조건에서 구한 포함률, 평균 구간 폭, Winkler 점수를 각각 평균하여 비교했습니다.

또한 재배 주기별, 예측 시간별로 세 보정 기법의 성능을 비교했습니다. 평가 기간이 재배 주기당 이틀로 제한되어 있어 특정 재배 주기에서 나타난 성능 차이가 다른 재배 주기에서도 반복되는지 살펴봤습니다.

### 보정 기법별 예측구간 산출 방법

각 재배 주기에서 입력 길이와 예측 시간별로 SVR의 예측값을 구했습니다. 예측 대상 시각의 실제 관측값에서 예측값을 뺀 값을 잔차로 정의했습니다. 세 기법 모두 목표 포함률을 90%로 설정하고, 예측 시점까지 실제 관측값을 확인한 잔차만 사용했습니다.

**Table 6. 보정 기법별 매개변수 설정** &nbsp; <a href="tables/table06_calibration_settings.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 6 PDF"></a> <a href="tables/table06_calibration_settings.csv"><img align="middle" src="assets/csv.svg" alt="Table 6 CSV"></a>

![보정 기법별 매개변수 설정](tables/table06_calibration_settings.ko.svg)

Split CP와 Rolling CP는 각 조건에서 한 번씩 실행했습니다. ResCP는 무작위 초기화에 따른 성능 차이를 고려하여 각 조건에서 시드를 0부터 4까지 바꿔 가며 5회 실행했습니다. 5회에 걸쳐 산출한 포함률, 평균 구간 폭, Winkler 점수를 각각 평균해 해당 조건의 결과로 사용했습니다. ResCP의 반복 실험을 포함한 전체 실행 횟수는 448회입니다.

#### Split CP &emsp;&hairsp;&nbsp; <a href="https://arxiv.org/pdf/1604.04173#page=10" title="Lei et al. — Distribution-Free Predictive Inference for Regression, Algorithm 2"><img align="top" height="22" alt="Split CP 참고 논문" src="assets/split-cp-paper.svg"></a>

보정 기간의 절대오차 $n$개를 작은 값부터 정렬하고, $k$번째 절대오차를 보정 분위수 $q$로 사용했습니다. 목표 포함률이 90%이므로 $\alpha=0.1$로 설정했습니다.

```math
k=\lceil(n+1)(1-\alpha)\rceil
=\lceil277\times0.9\rceil=250
```

보정 기간의 절대오차 276개 중 250번째 값을 SVR 예측값 $\hat{y}_t$에서 빼고 더해 예측구간 $C_t$를 산출했습니다. 평가 기간에는 $q$를 고정해 구간 폭을 일정하게 유지했습니다.

```math
C_t=[\hat{y}_t-q,\;\hat{y}_t+q]
```

#### Rolling CP &nbsp; <a href="https://arxiv.org/pdf/2511.13608#page=8" title="Stocker et al. — A Gentle Introduction to Conformal Time Series Forecasting, sliding window"><img align="top" height="22" alt="Rolling CP 참고 논문" src="assets/rolling-cp-paper.svg"></a>

새로운 예측 오차를 확인할 때마다 가장 오래된 오차를 제외하고 최근 276개의 절대오차 중 250번째 값을 다시 구했습니다. 예측 시점 $t$에 적용한 보정 분위수를 $q_t$로 나타냈습니다.

```math
C_t=[\hat{y}_t-q_t,\;\hat{y}_t+q_t]
```

#### ResCP &emsp;&ensp;&thinsp;&thinsp;&nbsp; <a href="https://arxiv.org/html/2510.05060v3" title="ResCP v3"><img align="top" height="22" alt="ResCP 원논문" src="assets/paper.svg"></a> <a href="https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f/reservoir_conformal_prediction"><img align="top" height="22" alt="검토한 공식 코드" src="assets/source.svg"></a>

원논문 3.1절과 부록 C를 공식 코드의 `run_RExCP_sampling.py`, `src/reservoir_conformal_residual_sampler.py`, `configs/sampler/beijing_rnn.yaml`과 대조했습니다. 원논문을 참고해 리저버 크기와 연결 비율, 활성화 함수를 정하고 잡음은 추가하지 않았습니다. 모든 실험 조건에서 Table 6의 설정을 유지했습니다.

새로 확인한 잔차를 보정 기간의 평균과 표준편차로 표준화한 뒤 반향 상태 네트워크에 입력했습니다. $j$번째로 확인한 표준화 잔차를 $z_j$라 할 때 리저버의 상태벡터 $\mathbf{h}_j$를 다음과 같이 갱신했습니다.

```math
\mathbf{h}_j=0.2\mathbf{h}_{j-1}
+0.8\tanh(W\mathbf{h}_{j-1}+\mathbf{w}_{\mathrm{in}}z_j+\mathbf{b})
```

$W$는 리저버 내부의 연결 가중치, $\mathbf{w}_{\mathrm{in}}$은 입력 가중치, $\mathbf{b}$는 편향입니다. 초기 상태는 영벡터로 설정하고 새로 확인한 잔차가 없으면 이전 상태를 유지했습니다.

각 재배 주기와 예측 조건별로 잔차를 따로 관리했습니다. 예를 들어 낮 12시에 오후 2시의 상대습도를 예측하면 오후 2시에 확인한 잔차를 낮 12시의 상태벡터와 연결했습니다. 이 잔차는 오후 2시부터 사용했습니다.

실제 관측값을 확인한 최근 276개 예측을 오래된 순서대로 나열했습니다. 각 예측을 내놓을 당시의 상태벡터와 현재 상태벡터 간 코사인 유사도를 $s_{t,i}$로 나타냈습니다. 두 벡터 중 하나가 영벡터이면 유사도를 0으로 설정했습니다.

```math
w_{t,i}=\frac{(i-1)\exp(s_{t,i}/0.3)}
{\sum_{r=1}^{276}(r-1)\exp(s_{t,r}/0.3)},
\qquad i=1,\ldots,276
```

공식 코드의 베이징 데이터 예시에 따라 상태벡터의 유사도와 기록의 최신성을 함께 반영했습니다. 따라서 Rolling CP와의 성능 차이를 유사도에 따른 가중치만으로 설명하기는 어렵습니다. 산출한 가중치에 따라 잔차 276개를 복원추출했으며 잔차의 원래 단위와 부호를 유지했습니다.

재추출한 잔차의 $p$ 분위수를 $Q_t(p)$로 나타냈습니다. 하한의 분위수 수준 $\beta$를 0.001부터 0.099까지 등간격으로 100개 설정하고, 상한의 분위수 수준은 각각 0.9만큼 높게 설정했습니다. 하한의 분위수 수준 100개로 구성한 후보 집합 $B$에서 구간 폭이 가장 좁아지는 $\beta_t$를 선택했습니다.

```math
\beta_t=\underset{\beta\in B}{\arg\min}
\left[Q_t(\beta+0.9)-Q_t(\beta)\right]
```

```math
C_t=[\hat{y}_t+Q_t(\beta_t),\;\hat{y}_t+Q_t(\beta_t+0.9)]
```

따라서 ResCP에서는 SVR 예측값에서 하한과 상한까지의 거리가 서로 다를 수 있습니다. 실제 포함률이 목표인 90%에 도달했는지는 평가 기간의 관측값으로 확인했습니다.

## SVR 예측 결과 &nbsp;<a href="results/svr_metrics.csv" title="조건별 SVR 예측 오차 CSV"><img align="top" height="42" alt="SVR 예측 오차 CSV" src="assets/csv-heading.svg"></a>

각 조건에서 처음 4일의 데이터로 SVR을 학습한 뒤 같은 모델로 보정 기간과 평가 기간의 습도를 예측했습니다. 64개 조건에서 각각 276번씩 예측해 **보정용 17,664건과 평가용 17,664건**을 만들었습니다.

![과거 기록의 길이와 예측 시간에 따른 평가 오차](figures/fig04_errors.svg)

**Fig. 4. 과거 기록의 길이와 예측 시간에 따른 평가 오차** &nbsp; <a href="figures/fig04_errors.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 4 PDF"></a> <a href="results/input_horizon.csv"><img align="middle" src="assets/csv.svg" alt="그림 4 수치 CSV"></a>

행은 입력 길이, 열은 예측 시간을 나타냅니다. 각 칸은 네 재배 주기에서 얻은 예측값 1,104개를 바탕으로 산출한 결과입니다. 주황색 테두리는 각 예측 시간에서 오차가 가장 작은 입력 길이를 나타냅니다.

색상 범위는 MAE가 0.456%p에서 1.371%p, RMSE가 1.174%p에서 2.860%p입니다. 각 그림에서 색이 진할수록 오차가 크며, 같은 색이라도 두 그림에서 나타내는 오차의 크기는 다릅니다.

10분 뒤의 상대습도를 예측할 때 30분 입력의 전체 MAE는 0.456%p, RMSE는 1.174%p였습니다. T2에서 30분 입력의 MAE는 1시간 입력보다 0.132%p 낮았습니다. 이 차이는 T1, T3, T4에서 1시간 입력으로 줄어든 MAE의 합보다 컸습니다. 2시간 뒤를 예측할 때는 1시간 입력에서 MAE가, 2시간 입력에서 RMSE가 가장 낮았습니다.

> 본 연구에서는 30분의 데이터를 입력하여 10분 뒤의 상대습도를 예측한 경우 전체 평균 MAE와 RMSE가 가장 낮았습니다. 다만 1시간의 데이터를 입력한 경우에도 전체 평균 MAE의 차이는 0.008%p에 불과했으며, 네 재배 주기 중 세 주기에서 가장 낮은 MAE를 기록했습니다.
>
> 또한 1시간의 입력 길이는 재배 주기와 예측 시간에 따른 16개 조건 중 8개 조건에서 가장 낮은 MAE를 기록했습니다. 이러한 결과는 학습 데이터가 제한된 환경에서 재배 주기별 예측 성능의 일관성을 고려할 경우, 1시간의 데이터를 입력하여 10분 뒤의 상대습도를 예측하는 방식을 우선적으로 고려할 수 있음을 시사합니다.
>
> 다만 본 연구에서는 입력 길이와 예측 시간에 따른 등각예측 기법의 성능 변화를 확인하기 위해 특정 조합으로 실험 조건을 제한하지 않고 16개 조합을 모두 사용했습니다.

## 예측 오차 분석

본 연구에서 비교하는 세 가지 등각예측 기법은 과거 예측 오차를 바탕으로 예측구간을 산출합니다. 따라서 각 보정 기법의 성능을 비교하기에 앞서 SVR의 잔차와 절대오차 분포를 통해 큰 오차가 특정 방향에 집중되는지 살펴봤습니다. 또한 예측 시점에 확인할 수 있는 과거 오차와 이후 발생한 오차의 연관성을 분석하고, 특정 시간대에 큰 오차가 반복되는지 확인했습니다.

### 잔차와 절대오차의 분포

![입력 길이와 예측 시간에 따른 잔차와 절대오차의 분포](figures/fig05_distribution.svg)

**Fig. 5. 입력 길이와 예측 시간에 따른 잔차와 절대오차의 분포** &nbsp; <a href="figures/fig05_distribution.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 5 PDF"></a> <a href="results/error_quantiles_by_condition.csv"><img align="middle" src="assets/csv.svg" alt="그림 5 수치 CSV"></a>

그림 5는 입력 길이와 예측 시간에 따른 16개 조합별 잔차와 절대오차의 분포를 나타냅니다. 각 조합에는 네 재배 주기에서 얻은 평가 표본 1,104개를 사용했습니다. 두 그림의 가로선은 제5백분위수부터 제95백분위수까지의 범위를 나타냅니다.

**그림 5(a)**는 실제 관측값에서 예측값을 뺀 잔차의 분포입니다. 잔차가 음수이면 상대습도를 실제보다 높게 예측한 과대예측을, 양수이면 실제보다 낮게 예측한 과소예측을 의미합니다. 잔차가 0에서 멀어질수록 예측 오차가 큽니다. 흰 점은 중앙값이며 초록색 숫자는 제5백분위수입니다.

네 가지 입력 길이 모두 예측 시간이 길어질수록 잔차의 분포가 음의 방향으로 더 길게 나타났습니다. **16개 조합 모두에서 절대오차가 큰 상위 10%의 과대예측 비율이 해당 조합의 전체 과대예측 비율보다 높았습니다.** 특히 최근 2시간의 데이터로 1시간 뒤의 상대습도를 예측한 경우 전체 과대예측 비율은 44.3%였으나, 절대오차 상위 111건 중에서는 103건이 과대예측으로 나타나 그 비율이 92.8%에 달했습니다.

**그림 5(b)**는 잔차에 절댓값을 취해 예측 오차의 크기를 나타낸 그림입니다. 절대오차가 0에 가까울수록 예측값과 실제 관측값의 차이가 작습니다. 상자 안의 세로선은 중앙값이며, 상자는 제25백분위수부터 제75백분위수까지의 범위입니다. **중앙값이 왼쪽에 있을수록 전반적인 오차가 작고, 상자의 폭이 좁을수록 가운데 50%에 해당하는 오차의 크기가 서로 비슷합니다.**

파란색 숫자는 절대오차의 제95백분위수입니다. 각 조합에서 예측한 1,104건 중 약 95%의 절대오차가 이 값 이하입니다. 이 값이 작을수록 전체 예측의 약 95%가 더 작은 오차 범위에 들어옵니다.

네 가지 입력 길이 모두 예측 시간이 길어질수록 절대오차의 제95백분위수가 증가했습니다. 입력 길이를 10분에서 2시간으로 늘렸을 때 10분, 30분, 1시간 뒤 예측에서는 제95백분위수가 낮아졌으나, 2시간 뒤 예측에서는 오히려 7.25%p에서 7.58%p로 높아졌습니다.

> 1시간 뒤의 상대습도를 예측할 때 입력 길이를 10분에서 2시간으로 늘리자 절대오차의 제95백분위수는 5.93%p에서 5.08%p로 낮아졌습니다. 반면 절대오차 상위 10%에서 과대예측이 차지하는 비율은 80.2%에서 92.8%로 높아졌습니다. **전체 예측의 약 95%가 더 작은 오차 범위에 들어왔지만, 크게 빗나간 경우에는 실제 상대습도가 예측값보다 낮은 쪽으로 더 치우쳤습니다.**
>
> 이처럼 과대예측이 두드러질 때는 실제 관측값이 예측구간의 하한을 자주 벗어날 수 있습니다. Split CP와 Rolling CP는 하한을 낮추는 만큼 상한도 높아지므로 구간이 필요 이상으로 넓어질 수 있습니다.
>
> 이에 따라 상한과 하한을 따로 조정하는 ResCP가 두 기법에 비해 실제 관측값이 하한을 벗어나는 횟수를 줄일 수 있는지, 더 좁은 예측구간으로 목표 포함률 90%를 달성할 수 있는지 살펴봤습니다.

### 예측 오차의 자기상관

Rolling CP와 ResCP는 과거의 예측 오차를 활용하여 예측구간을 조정합니다. 본 연구에서는 과거의 예측 오차를 활용하는 것이 현재의 예측 오차를 추정하는 데 얼마나 유용한지 확인하기 위해 자기상관을 분석했습니다.

자기상관은 같은 시계열에서 일정한 시간 간격을 두고 두 값의 연관성을 측정하는 지표입니다. **잔차의 자기상관**을 통해 과대예측이나 과소예측이 지속되는 경향을, **절대오차의 자기상관**을 통해 예측 오차가 크게 발생한 이후에도 큰 오차가 지속되는 경향을 살펴봤습니다.

![시간 간격에 따른 잔차와 절대오차의 자기상관](figures/fig06_acf.svg)

**Fig. 6. 시간 간격에 따른 잔차와 절대오차의 자기상관** &nbsp; <a href="figures/fig06_acf.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 6 PDF"></a> <a href="results/acf_grid.csv"><img align="middle" src="assets/csv.svg" alt="그림 6 수치 CSV"></a>

그림 6은 현재의 예측 오차와 10분 전부터 120분 전까지의 예측 오차 사이의 자기상관을 나타냅니다. 파란색 실선은 잔차, 주황색 파선은 절대오차의 자기상관입니다. 자기상관이 1에 가까울수록 두 시점의 오차가 유사한 경향을 보이며, 0에 가까울수록 선형적인 연관성이 약합니다.

본 연구에서는 10분 단위의 상대습도 데이터를 사용하여 10분마다 예측을 수행했습니다. 따라서 연속된 두 예측 사이의 최소 시간 간격인 10분을 기준으로 예측 오차의 자기상관을 비교했습니다.

10분 뒤의 상대습도를 예측하는 경우 직전 예측의 실제 오차를 다음 예측에 바로 활용할 수 있습니다. 반면 2시간 뒤의 상대습도를 예측하는 경우 직전 예측의 실제 오차를 확인하기까지 1시간 50분을 더 기다려야 합니다. 따라서 최근에 예측 오차가 급격히 증가하더라도 이러한 변화를 예측구간에 즉시 반영하기 어렵습니다.

**이에 따라 연속된 두 예측의 오차 사이에 나타나는 자기상관과 실제 예측구간 산출에 활용할 수 있는 가장 최근 오차와의 자기상관을 비교했습니다.**

주황색 빈 원은 10분 전 예측과의 절대오차 자기상관이며, 주황색 채운 원은 예측 시점에서 실제로 확인할 수 있는 가장 최근 오차와의 절대오차 자기상관입니다. 10분 뒤 예측에서는 두 값이 동일합니다.

**네 가지 입력 길이 모두 예측 시간이 길어질수록 10분 간격의 절대오차 자기상관은 높아졌으나, 실제로 활용할 수 있는 가장 최근 오차와의 자기상관은 낮아졌습니다.**

**Table 7. 예측 시간별 절대오차 자기상관** &nbsp; <a href="tables/table07_acf.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 7 PDF"></a> <a href="tables/table07_acf.csv"><img align="middle" src="assets/csv.svg" alt="Table 7 CSV"></a>

![예측 시간별 절대오차 자기상관](tables/table07_acf.ko.svg)

입력 길이별로 네 재배 주기의 자기상관을 평균한 뒤, 네 가지 입력 길이에서 나타난 최솟값과 최댓값을 표시했습니다.

> 2시간 뒤의 상대습도를 예측한 경우 10분 전의 예측 오차와는 높은 자기상관을 보였습니다. 그러나 해당 오차를 확인하기 위해서는 1시간 50분을 더 기다려야 합니다. 실제 예측구간을 산출하는 데 활용할 수 있는 2시간 전의 예측 오차와는 자기상관이 0.03에서 0.05에 불과했습니다.
>
> **예측 시간이 길어질수록 과거 오차와의 연관성이 높은 시점에는 아직 실제 오차를 확인할 수 없으며, 실제 오차를 확인할 수 있는 시점에는 연관성이 상당히 약해져 있었습니다.**
>
> 이러한 결과는 Rolling CP와 ResCP가 새로운 예측 오차를 지속적으로 반영하더라도 예측 시간이 길어질수록 최근의 오차 변화를 충분히 반영하지 못할 가능성이 있음을 시사합니다.

### 시간대별 예측 오차

앞서 예측 시간이 길어질수록 예측 당시 확인할 수 있는 가장 최근의 절대오차와 이번 예측의 절대오차 사이에 연관성이 약해지는 것을 확인했습니다. 이번에는 하루 중 비슷한 시간대에 큰 오차가 반복되는지 살펴봤습니다.

![재배 주기 및 예측 시간에 따른 시간대별 평균 절대오차](figures/fig07_hourly.svg)

**Fig. 7. 재배 주기 및 예측 시간에 따른 시간대별 평균 절대오차** &nbsp; <a href="figures/fig07_hourly.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 7 PDF"></a> <a href="results/hourly_errors.csv"><img align="middle" src="assets/csv.svg" alt="그림 7 수치 CSV"></a>

그림 7의 가로축은 기록 장치에 저장된 상대습도 측정 시각입니다. 예를 들어 2시간 뒤 예측에서 밤 11시대의 막대는 밤 9시대에 예측한 상대습도와 밤 11시대에 관측한 상대습도 사이의 평균 절대오차를 나타냅니다.

각 측정 시점에서 네 가지 입력 길이로 예측한 절대오차를 평균한 뒤, 재배 주기별로 평가 기간 이틀 동안의 시간대별 MAE를 구했습니다. 주황색 막대는 MAE가 가장 높은 시간대이며, 위에 표시한 숫자는 해당 시간대와 MAE입니다.

10분 뒤 예측에서 MAE가 가장 높은 시간대는 T1에서 자정 직후인 0시대, T2에서 오후 1시대, T3에서 밤 11시대, T4에서 밤 10시대였습니다.

**30분, 1시간, 2시간 뒤 예측에서는 T1, T2, T3 모두 밤 11시대에, T4는 밤 10시대에 MAE가 가장 높았습니다.** 다만 T4의 2시간 뒤 예측에서 밤 10시대와 11시대의 MAE는 각각 6.611%p와 6.574%p로 차이는 0.037%p에 불과했습니다.

네 재배 주기를 합산한 결과, 2시간 뒤 예측의 MAE는 밤 11시대에 **7.823%p**, 나머지 시간대에 **1.065%p**였습니다. 밤 11시대의 측정 시점 48개 중 39개에서는 네 가지 입력 길이로 예측한 결과가 모두 2시간 뒤 예측 전체에서 절대오차가 큰 상위 10%에 들었습니다.

> 최근에 확인한 오차와의 연관성이 약하더라도 하루 중 비슷한 시간대에 큰 오차가 반복될 수 있습니다. 특히 재배 주기와 입력 길이가 달라지더라도 밤 10시부터 자정 사이에 큰 오차가 집중되는 경향을 보였습니다.
>
> 2시간 뒤 예측에서 밤 11시대는 전체 평가 시점 1,104개 중 48개입니다. 이 48개 시점에서 실제 관측값이 모두 예측구간을 벗어나더라도 나머지 시점에서 모두 포함되면 전체 포함률은 **95.7%**입니다.
>
> **이는 전체 포함률이 목표 포함률을 충족하더라도 예측 오차가 집중되는 특정 시간대에서는 예측구간의 신뢰성이 낮아질 수 있음을 시사합니다.**

밤 11시대는 각 재배 주기의 평가 결과를 살펴본 뒤 선정했습니다. 평가 기간이 주기별로 이틀이므로 다른 기간에도 같은 시간대에 오차가 집중되는지는 추가로 확인할 필요가 있습니다.

## 예측구간 비교 결과

앞서 SVR의 예측 오차를 분석한 결과, 큰 오차가 발생한 경우 상대습도를 실제보다 높게 예측하는 경향이 나타났습니다. 또한 예측 시간이 길어질수록 예측 시점에 확인할 수 있는 가장 최근의 절대오차와 현재 절대오차 사이의 자기상관이 낮아졌으며, 재배 주기와 입력 길이가 달라지더라도 밤 10시부터 자정 사이에 큰 오차가 집중되는 경향을 확인했습니다.

이러한 예측 오차의 특성이 세 가지 등각예측 기법의 예측구간 형성에 어떠한 영향을 미치는지 살펴봤습니다. 특히 예측 시간이 길어짐에 따라 각 기법의 성능 차이가 언제부터 나타나는지, 예측 오차가 집중되는 시간대와 상대습도가 급격히 변화하는 상황에서도 목표 포함률을 유지하는지 확인했습니다.

### 입력 길이와 예측 시간에 따른 보정 기법의 성능

![입력 길이와 예측 시간에 따른 포함률, 평균 구간 폭과 Winkler 점수](figures/fig08_grid.svg)

**Fig. 8. 입력 길이와 예측 시간에 따른 등각예측 기법별 성능 비교** &nbsp; <a href="figures/fig08_grid.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 8 PDF"></a> <a href="results/interval_grid.csv"><img align="middle" src="assets/csv.svg" alt="그림 8 수치 CSV"></a>

**Table 8. 보정 기법별 전체 평균 성능** &nbsp; <a href="tables/table08_performance.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 8 PDF"></a> <a href="results/interval_summary.csv"><img align="middle" src="assets/csv.svg" alt="Table 8 CSV"></a>

![보정 기법별 전체 평균 성능](tables/table08_performance.ko.svg)

<a href="results/interval_conditions.csv"><img align="middle" src="assets/csv.svg" alt="192개 조건별 결과 CSV"></a> 192개 조건별 결과

그림 8은 SVR에 입력한 과거 상대습도 기록의 길이에 따라 세 기법의 성능을 비교한 결과입니다. 각 그래프의 가로축은 몇 분 또는 몇 시간 뒤의 상대습도를 예측했는지 나타냅니다. 각 점은 네 재배 주기의 평균이며, 포함률 그래프의 회색 점선은 목표 포함률 90%를 나타냅니다.

**포함률**은 입력 길이와 예측 시간에 따른 16개 조합에서 Split CP가 88.68–90.85%, Rolling CP가 89.49–90.67%였습니다. ResCP는 85.62–86.99%로 16개 조합 모두 목표 포함률에 미치지 못했습니다. 다만 재배 주기별로 나누어 보면 64개 조건 중 9개에서 90% 이상을 기록했습니다.

일부 그래프에서는 두 기법의 값이 비슷해 점이 겹쳐 보입니다. 이 중 Split CP와 Rolling CP의 포함률이 실제로 같은 경우는 두 가지였습니다. 10분의 데이터를 입력해 1시간 뒤를 예측했을 때는 두 기법 모두 89.86%, 1시간의 데이터를 입력해 2시간 뒤를 예측했을 때는 모두 90.49%였습니다.

> **포함률이 같아도 실제 관측값을 놓친 시점은 달랐습니다.** 10분의 데이터로 1시간 뒤를 예측한 경우 두 기법 모두 1,104개 시점 중 992개에서 실제 관측값을 포함했습니다. 이 중 984개 시점에서는 두 기법 모두 관측값을 포함했고, Split CP만 포함한 시점과 Rolling CP만 포함한 시점이 각각 8개였습니다. 1시간의 데이터로 2시간 뒤를 예측한 경우에도 [한 기법만 관측값을 포함한 시점](results/paired_coverage.csv)이 각각 10개였습니다.

**평균 예측구간 폭**은 세 기법 모두 예측 시간이 길어질수록 넓어졌습니다. Split CP는 각 조건의 보정 기간에 정한 폭을 평가 기간 동안 유지합니다. 입력 길이나 예측 시간이 달라지면 보정에 사용하는 SVR의 예측 오차도 달라지므로 조건에 따라 구간 폭이 달라집니다.

ResCP는 16개 조합 모두에서 예측구간이 가장 좁았습니다. 예를 들어 1시간의 데이터로 2시간 뒤를 예측했을 때 평균 구간 폭은 Split CP가 8.60%p, Rolling CP가 8.14%p, ResCP가 6.33%p였습니다. 같은 조건에서 포함률은 Split CP와 Rolling CP가 90.49%, ResCP가 85.62%였습니다.

**Winkler 점수**는 10분과 30분 뒤 예측에서 입력 길이에 관계없이 ResCP가 가장 낮았습니다. 1시간 뒤 예측에서는 2시간의 데이터를 입력한 경우에만 ResCP가 가장 낮았으며, 나머지 세 경우에는 Split CP가 가장 낮았습니다. 2시간 뒤 예측에서는 네 가지 입력 길이 모두 Split CP가 가장 낮았습니다.

> ResCP는 목표 포함률에 미치지 못했는데도 10분과 30분 뒤 예측에서 Winkler 점수가 가장 낮았습니다. Winkler 점수에는 구간 폭과 함께 실제 관측값이 구간을 얼마나 멀리 벗어났는지도 반영됩니다. 10분과 30분 뒤 예측에서는 이탈 거리에 따른 벌점을 더해도 구간 폭이 좁은 ResCP가 유리했습니다. 반면 2시간 뒤 예측에서는 ResCP의 구간이 가장 좁았지만 Winkler 점수는 세 기법 중 가장 높았습니다.
>
> 그림 6에서 예측 시간이 길어질수록 가장 최근에 확인한 절대오차와 이번 예측의 절대오차 사이의 자기상관이 낮아졌습니다. 오차를 늦게 확인하는 것이 각 기법의 성능에 얼마나 영향을 미쳤는지 알아보려면 예측값을 그대로 두고 오차를 반영하는 시점만 바꿔 비교할 필요가 있습니다.

### 예측 오차 집중 시간대의 포함률 및 구간 이탈 분석

그림 7에서 밤 10시부터 자정 사이에 큰 오차가 집중되는 경향을 확인했습니다. 네 재배 주기를 합산했을 때 네 가지 예측 시간 모두 밤 11시대에 MAE가 가장 높아, 이 시간대에 실제 상대습도가 예측구간을 얼마나 자주 벗어났는지 살펴봤습니다.

![밤 11시대의 입력 길이와 예측 시간별 포함률 및 이탈 방향](figures/fig09_night.svg)

**Fig. 9. 밤 11시대의 입력 길이와 예측 시간별 포함률 및 이탈 방향** &nbsp; <a href="figures/fig09_night.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 9 PDF"></a> <a href="results/interval_night_grid.csv"><img align="middle" src="assets/csv.svg" alt="그림 9 수치 CSV"></a>

**Table 9. 예측 시간별 밤 11시대와 그 외 시간대의 포함률 및 평균 구간 폭** &nbsp; <a href="tables/table09_night.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 9 PDF"></a> <a href="tables/table09_night.csv"><img align="middle" src="assets/csv.svg" alt="Table 9 CSV"></a>

![예측 시간별 밤 11시대와 그 외 시간대의 포함률 및 평균 구간 폭](tables/table09_night.ko.svg)

<a href="results/interval_by_time.csv"><img align="middle" src="assets/csv.svg" alt="시간대별 비교 CSV"></a> 시간대별 결과

그림 9는 입력 길이와 예측 시간에 따른 16개 조합에서 세 기법의 하한 이탈률, 포함률, 상한 이탈률을 위에서부터 차례로 보여줍니다. 각 그림의 세로축은 입력 길이, 가로축은 예측 시간입니다. 색이 진할수록 해당 비율이 높습니다. 같은 기법에서 같은 위치에 있는 세 칸을 더하면 반올림에 따른 차이를 제외하고 100%가 됩니다.

가로축 아래의 n은 네 재배 주기에서 밤 11시대의 실제 관측값과 예측구간을 비교한 시점의 수입니다. 평가 마지막 날에는 밤 10시까지만 예측했으므로 10분과 30분 뒤 예측은 첫날 밤의 24개 시점만 비교했습니다. 1시간 뒤 예측은 마지막 날 밤 11시 정각까지, 2시간 뒤 예측은 밤 11시대 전체를 비교할 수 있어 각각 28개와 48개 시점을 사용했습니다.

**밤 11시대에는 16개 조합 모두에서 세 기법의 포함률이 목표인 90%에 미치지 못했습니다.** 가장 높은 포함률은 2시간의 데이터를 입력해 10분 뒤를 예측한 Split CP의 58.33%였습니다. 예측 시간에 따라 비교한 시점이 달라 네 가지 예측 시간에 공통으로 포함된 24개 시점만 따로 살펴봤습니다. 이 경우에도 세 기법의 포함률은 모두 58.33% 이하였습니다.

2시간 뒤 예측에서는 입력 길이에 관계없이 세 기법 모두 48개 시점 중 같은 27개 시점에서 실제 상대습도가 하한보다 낮았습니다. 반면 상한 이탈률은 1시간의 데이터를 입력한 경우 Rolling CP가 16.67%, Split CP가 25.00%, ResCP가 41.25%였습니다. 이때 포함률은 각각 27.08%, 18.75%, 2.50%였습니다.

ResCP의 포함률 2.50%는 같은 48개 시점에 대해 5회 실행한 결과를 평균한 값입니다. 총 240개의 예측구간 중 6개가 실제 관측값을 포함했습니다.

표 9는 네 가지 입력 길이의 결과를 평균해 밤 11시대와 그 외 시간대를 비교한 결과입니다. **네 가지 예측 시간 모두 세 기법의 포함률이 밤 11시대에 더 낮았습니다.** Split CP의 평균 구간 폭은 두 시간대에서 같았고, Rolling CP는 밤 11시대에 더 좁았습니다. ResCP는 10분과 30분 뒤 예측에서는 밤 11시대에 구간이 더 넓었으나, 1시간과 2시간 뒤 예측에서는 더 좁았습니다.

> 그림 8에서 1시간의 데이터로 2시간 뒤를 예측했을 때 Split CP와 Rolling CP의 전체 포함률은 90.49%로 같았습니다. 그러나 밤 11시대의 48개 시점 중 실제 관측값을 포함한 시점은 Split CP가 9개, Rolling CP가 13개였습니다.
>
> **두 기법의 차이는 실제 상대습도가 상한을 벗어난 횟수에서 나타났습니다.** 하한을 벗어난 시점은 같았지만 상한을 벗어난 시점은 Split CP가 12개, Rolling CP가 8개였습니다.

### 상대습도 하락과 반등 전후의 예측구간

앞서 SVR의 예측 결과를 비교했을 때 **30분의 데이터를 입력하여 10분 뒤의 상대습도를 예측한 경우** 네 재배 주기의 평균 MAE와 RMSE가 각각 0.456%p와 1.174%p로 가장 낮았습니다. 이 조건에서도 밤 11시대의 포함률은 Split CP가 25.0%, Rolling CP가 29.2%, ResCP가 36.7%였습니다. 실제 관측값이 어느 시점에 예측구간을 벗어났는지 확인하기 위해 해당 조건의 예측구간과 관측값을 함께 표시했습니다.

![30분의 상대습도 기록으로 예측한 10분 뒤의 예측구간과 실제 관측값](figures/fig10_examples.svg)

**Fig. 10. 30분 입력을 사용한 10분 뒤 예측구간과 상대습도 관측값** &nbsp; <a href="figures/fig10_examples.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 10 PDF"></a> <a href="results/interval_examples.csv"><img align="middle" src="assets/csv.svg" alt="그림 10 수치 CSV"></a>

그림 10은 각 재배 주기의 첫 평가일 밤 9시부터 다음 날 새벽 1시까지의 실제 상대습도와 각 측정 시각보다 10분 앞서 산출한 예측구간을 보여줍니다. 짙은 선은 실제 관측값, 색을 채운 띠는 예측구간입니다. 붉은 점은 구간을 벗어난 관측값이며, 옅은 노란색 배경은 밤 11시대입니다. 그림 9에서는 ResCP의 다섯 차례 실행 결과를 평균했으며, 그림 10에서는 첫 번째 실행인 시드 0의 예측구간을 표시했습니다.

T2의 4월 20일 밤 11시에는 상대습도가 44.64%까지 떨어졌습니다. 이때 실제 관측값은 Split CP와 Rolling CP의 하한보다 낮았으며 ResCP의 구간에만 포함됐습니다. 밤 11시 20분에는 상대습도가 66.05%까지 올라 Split CP와 ResCP의 상한을 넘어섰고, Rolling CP의 구간에만 포함됐습니다.

> 전체 평가 기간에 SVR의 평균 예측 오차가 가장 작았던 조건에서도 밤 11시대에는 세 기법 모두 실제 관측값의 절반 이상을 놓쳤습니다. T2의 사례에서는 상대습도가 하락할 때와 반등할 때 실제 관측값을 포함한 기법도 달랐습니다.

## 세 방법이 함께 놓친 순간과 차이가 난 순간

밤 11시의 습도를 두 시간 전에 예측한다고 해볼게요. 전날 같은 시각에도 예상보다 습도가 16%p 넘게 떨어졌습니다. 그런데 그 기록을 갖고 있던 세 방법 모두 다음 날 같은 하락을 놓쳤습니다. 30분 뒤 습도가 반등했을 때는 두 방법만 실제값을 포함했습니다. [T2의 실제 예측 기록](results/diagnostics/example.csv)에서 출발해 이 차이가 다른 날에도 나타나는지 살펴봤습니다.

### 비교 기준

- 네 재배 주기에서 과거 입력 길이와 예측 시간을 각각 10분, 30분, 1시간, 2시간으로 바꿨습니다. 64가지 SVR 예측에 세 방법을 적용한 192개 조건입니다. ResCP는 초기값 다섯 개의 평균을 씁니다.
- **예측 시간끼리 비교할 때**는 실제 습도를 측정한 시각을 맞췄습니다. 예측 시간별 1,104개 중 공통으로 남은 시점은 1,060개입니다. 밤 11시대에는 주기마다 첫날만 남아 총 24개입니다.
- **2시간 뒤 예측만 볼 때**는 두 밤의 48개를 모두 씁니다. 같은 시각에 입력 길이나 초기값을 바꿔 얻은 결과를 별개의 밤으로 세지 않았습니다.
- 목표 포함률은 90%입니다. 폭과 오차의 단위는 상대습도 %p입니다. Winkler 점수는 구간 폭에 구간 밖으로 벗어난 거리의 20배를 더한 값으로 낮을수록 좋습니다. 하락과 반등은 예측을 마친 뒤 실제 측정값으로 표시했습니다.

### 1. 상대습도 변화 방향과 크기에 따른 포함률

그림 2와 5에서 본 습도 변화와 오차 방향을 연결했습니다. 공통 측정 시점에서 30분 전보다 5%p 이상 내려간 시점은 27개, 그만큼 올라간 시점은 21개였습니다. 연속된 시점이 포함돼 있습니다.

![‘최근 30분간 습도 변화에 따른 포함률’ 비교 그림](figures/fig11_changes.svg)

**Fig. 11. 최근 30분간 습도 변화에 따른 포함률** &nbsp; <a href="figures/fig11_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 11 PDF"></a> <a href="results/diagnostics/direction.csv"><img align="middle" src="assets/csv.svg" alt="최근 30분간 습도 변화에 따른 포함률 CSV"></a>

**Table 10. 30분간 상대습도 변화에 따른 포함률** &nbsp; <a href="tables/table10_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 10 PDF"></a> <a href="tables/table10_changes.csv"><img align="middle" src="assets/csv.svg" alt="Table 10 CSV"></a>

![30분간 상대습도 변화에 따른 포함률](tables/table10_changes.ko.svg)

[30분 뒤 예측](results/diagnostics/matched_change.csv)에서는 세 방법이 하락 27개를 전부 놓쳤습니다. 2시간 뒤 예측에서 [SVR 절대오차가 큰 상위 10%](results/diagnostics/shared_failures.csv)인 442건 중 347건은 세 방법 모두에서 벗어났습니다. ResCP는 다섯 번 모두 놓친 경우만 셌습니다. 나머지 3,974건에서 이렇게 함께 놓친 경우는 3건이었습니다.

> 습도가 같은 크기로 움직여도 방향에 따라 결과가 달랐습니다. 큰 하락을 놓친 사례에서는 세 방법이 공유하는 SVR 예측값과 구간이 아래로 얼마나 열려 있었는지를 함께 봐야 합니다.

### 2. 최근 오차 반영에 따른 포함률 변화

그림 3에서 모델을 고를 때 SVR이 부진했던 T3가 평가 기간에도 가장 어려웠는지 확인했습니다. [평가 기간의 SVR 평균 절대오차](results/diagnostics/trials.csv)는 T1부터 0.87, 0.99, 0.94, 0.93으로 T2가 가장 컸습니다. 그런데 Split CP의 포함률은 T2에서 가장 높았습니다.

![‘Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측’ 비교 그림](figures/fig12_switch.svg)

**Fig. 12. Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측** &nbsp; <a href="figures/fig12_switch.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 12 PDF"></a> <a href="results/diagnostics/rolling_switch.csv"><img align="middle" src="assets/csv.svg" alt="Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측 CSV"></a>

**Table 11. 재배 주기별 절대오차와 보정 기법별 포함률** &nbsp; <a href="tables/table11_cycles.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 11 PDF"></a> <a href="tables/table11_cycles.csv"><img align="middle" src="assets/csv.svg" alt="Table 11 CSV"></a>

![재배 주기별 절대오차와 보정 기법별 포함률](tables/table11_cycles.ko.svg)

각 조건에서 276개 절대오차를 작은 순서로 놓고 [250번째 값](results/diagnostics/scale_check.csv)을 구했습니다. Split CP는 보정 기간의 이 값을 예측값 위아래에 더하고 뺍니다. 평가 기간의 값은 나중에 비교용으로만 계산했습니다. Rolling CP는 새 오차가 확인될 때마다 가장 오래된 오차를 교체합니다.

같은 예측 17,664건을 짝지으면 Rolling CP가 새로 포함한 205건 가운데 170건은 T4, 새로 놓친 144건 가운데 132건은 T1이었습니다. T1에서 평균 폭은 6.38에서 4.62로 줄었고 T4에서는 3.16에서 4.80으로 늘었습니다.

> T4에서는 보정 기간에 정한 폭이 이후의 큰 오차를 감당하기 어려웠습니다. T1에서는 최근 오차를 반영하며 폭을 줄였을 때 놓치는 경우가 늘었습니다. 전체 차이 61건만 보면 두 주기에서 반대로 나타난 효과가 가려집니다.

### 3. 입력 길이와 예측 시간에 따른 성능 변화

그림 4와 8에서 다룬 입력 길이는 SVR이 참고하는 습도 기록입니다. 구간을 만들 때 쓰는 오차 수는 276개로 같습니다. [공통 시각에서 본 포함률](results/diagnostics/matched_lookback.csv)은 다음과 같습니다.

**Table 12. 과거 입력 길이에 따른 포함률** &nbsp; <a href="tables/table12_lookback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 12 PDF"></a> <a href="tables/table12_lookback.csv"><img align="middle" src="assets/csv.svg" alt="Table 12 CSV"></a>

![과거 입력 길이에 따른 포함률](tables/table12_lookback.ko.svg)

ResCP의 평균 폭은 입력을 10분에서 2시간으로 늘리면 4.23에서 3.70으로 줄었지만 포함률은 여전히 90% 아래였습니다. 그림 8에서 [네 가지 입력 길이를 평균한 결과](results/interval_horizons.csv)와 비교할 수 있도록 [같은 습도 측정 시점의 포함률과 Winkler 점수](results/diagnostics/matched_horizon.csv)도 계산했습니다.

**Table 13. 예측 시간별 포함률과 최저 Winkler 점수** &nbsp; <a href="tables/table13_horizons.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 13 PDF"></a> <a href="tables/table13_horizons.csv"><img align="middle" src="assets/csv.svg" alt="Table 13 CSV"></a>

![예측 시간별 포함률과 최저 Winkler 점수](tables/table13_horizons.ko.svg)

전체 시각에서 ResCP 포함률은 10분 뒤 86.81%에서 2시간 뒤 85.98%로 떨어졌습니다. 같은 시각만 남기면 반대로 87.59%에서 88.67%로 올랐습니다. 1시간 뒤에는 점수 순위도 달라졌습니다. 2시간 뒤 점수는 Split CP 13.40, Rolling CP 13.44, ResCP 14.02였습니다.

> 예측 시간이 길수록 포함률이 낮아진다는 해석은 평가 시각을 맞췄을 때 유지되지 않았습니다. 포함률이 올라도 빗나간 거리가 크면 점수는 나빠질 수 있습니다.

### 4. 오차 확인 지연이 예측구간에 미치는 영향

그림 6에서 주황색 점으로 표시한 절대오차 자기상관을 [네 가지 입력 길이에 대해 평균하면](results/acf_mean.csv) 예측 시간이 길어질수록 0.54, 0.42, 0.20, 0.04로 낮아졌습니다. 예측 시간이 달라지면 SVR의 오차 자체도 바뀝니다. 그래서 이번에는 SVR 예측을 고정하고 [오차를 알려주는 시간만 늦췄습니다](results/diagnostics/feedback.csv). 10분 뒤 예측은 110분을 더 기다려 예측한 지 2시간이 지난 기록부터 썼습니다. 두 방식 모두 조건별 첫 12건을 빼고 264건씩 비교했습니다.

**Table 14. 오차 확인을 늦췄을 때 10분 뒤 예측의 성능 변화** &nbsp; <a href="tables/table14_feedback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 14 PDF"></a> <a href="tables/table14_feedback.csv"><img align="middle" src="assets/csv.svg" alt="Table 14 CSV"></a>

![오차 확인을 늦췄을 때 10분 뒤 예측의 성능 변화](tables/table14_feedback.ko.svg)

30분 뒤 ResCP는 포함률이 87.36%에서 87.41%로 소폭 올랐지만 점수는 10.31에서 11.15로 나빠졌습니다.

> 최근 오차를 빨리 확인하는 이점은 구간 폭에서도 나타났습니다. 이 실험은 짧은 예측에서 오차 확인을 늦춰 본 것이므로 2시간 뒤 예측의 실패를 지연만으로 설명하기는 어렵습니다.

#### 상대습도 하락 확인 후 구간 폭의 변화

그림 2의 질문으로 돌아가 네 주기의 첫 평가일 밤을 봤습니다. 밤 9시 이후 처음으로 30분 전보다 5%p 이상 낮아진 순간을 0분으로 잡았습니다. 다음 두 시간까지 추적할 수 있는 첫날만 사용했습니다.

![‘하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭’ 비교 그림](figures/fig13_response.svg)

**Fig. 13. 하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭** &nbsp; <a href="figures/fig13_response.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 13 PDF"></a> <a href="results/diagnostics/response.csv"><img align="middle" src="assets/csv.svg" alt="하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭 CSV"></a>

**Table 15. 습도 하락 확인 전후에 산출한 2시간 뒤 예측구간의 폭** &nbsp; <a href="tables/table15_response.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 15 PDF"></a> <a href="tables/table15_response.csv"><img align="middle" src="assets/csv.svg" alt="Table 15 CSV"></a>

![습도 하락 확인 전후에 산출한 2시간 뒤 예측구간의 폭](tables/table15_response.ko.svg)

확인 직후 직전보다 폭이 10% 이상 넓어진 비율은 ResCP 50%, 다른 두 방법은 0%였습니다. 2시간 후에는 ResCP 96.25%, Rolling CP 25%, Split CP 0%였습니다. [같은 날 6시간 앞선 구간](results/diagnostics/earlier_window.csv)과 [처음 10% 이상 넓어진 시각](results/diagnostics/first_widening.csv)도 기록했습니다.

> ResCP는 하락을 확인한 뒤 비교적 빠르게 반응했습니다. 다만 밤 11시에 실제 습도를 보고 넓힌 구간은 새벽 1시를 위한 것입니다. 밤 9시에 이미 내놓은 밤 11시 예측에는 도움이 되지 않습니다.

### 5. 반등 전후 세 기법의 구간 이탈률

그림 9와 10에서 살펴본 밤 11시대를 두 평가일에 걸쳐 비교했습니다. 2시간 뒤 예측에서 밤 11시대는 전체의 4.35%였지만 [전체 Winkler 점수 합계에서 차지한 비중](results/diagnostics/night_share.csv)은 Split CP 24.55%, Rolling CP 26.02%, ResCP 30.96%였습니다.

하락이 시작된 뒤 그때까지의 최저 습도보다 5%p 이상 오른 첫 시각부터 그날 밤 11시 50분까지를 반등 후로 표시했습니다. 반등 전에는 낮은 상태로 머물던 시간도 포함됩니다.

![‘반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리’ 비교 그림](figures/fig14_rebound.svg)

**Fig. 14. 반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리** &nbsp; <a href="figures/fig14_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 14 PDF"></a> <a href="results/diagnostics/phase.csv"><img align="middle" src="assets/csv.svg" alt="반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리 CSV"></a>

**Table 16. 습도 반등 전후의 포함률과 상하한 이탈률** &nbsp; <a href="tables/table16_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 16 PDF"></a> <a href="tables/table16_rebound.csv"><img align="middle" src="assets/csv.svg" alt="Table 16 CSV"></a>

![습도 반등 전후의 포함률과 상하한 이탈률](tables/table16_rebound.ko.svg)

[반등 기준](results/diagnostics/rebound_check.csv)을 3, 5, 7%p로 바꾸면 반등 후 시점은 24, 23, 22개로 달라졌고 평균 포함률 순서는 같았습니다. [주기별로](results/diagnostics/phase_trial.csv) T1은 이 시간 안에 반등하지 않았습니다. T2에서는 Split CP가 Rolling CP보다 2.78%p 높았고 T3는 같았습니다. T4에서는 Rolling CP가 50%, Split CP가 10%였습니다.

> 반등 후 세 방법의 하한 아래로 벗어난 비율은 같았습니다. 차이는 상한에서 났습니다. Rolling CP가 평균에서 앞선 데는 T4의 영향이 컸습니다.

#### 보정에 사용한 과거 오차의 크기와 빈도

Split CP와 Rolling CP에서 현재 절대오차가 구간 안에 들려면 과거 276개 중 현재만큼 크거나 더 큰 절대오차가 적어도 27개 필요합니다. 그래야 작은 순서로 250번째 값이 현재 오차보다 작아지지 않습니다.

반등 전 25시점에 입력 길이 네 가지를 적용한 100건에서 [이 조건을 만족하는 과거 기록 수](results/diagnostics/history_rank.csv)는 평균 12.50개와 9.92개였습니다. 그런 기록이 하나도 없었던 경우는 각각 2건과 3건뿐이었습니다. 27개에 도달한 경우는 없었습니다.

ResCP에서는 반등 전 실제 잔차만큼 낮거나 더 낮은 잔차에 배정된 가중치 합이 평균 2.00%였습니다. 반등 후 실제 잔차만큼 높거나 더 높은 쪽에는 평균 10.15%가 배정됐습니다. 이 값은 과거 오차를 다시 뽑기 전의 비중입니다. 실제 구간은 다시 뽑은 표본에서 정하므로 이 비중만으로 포함 여부를 판정할 수 없습니다.

그림 7에서 밤 11시대에 큰 오차가 집중되어 ResCP가 전날 같은 시각의 오차에 부여한 가중치를 확인했습니다. ResCP가 밤 11시대에 참고한 960건의 [가중치 기록](results/diagnostics/weights.csv)에는 모두 전날 같은 시각이 있었습니다. 그 한 시점의 평균 비중은 0.41%였습니다. 전날 같은 시각 전후 30분을 합치면 반등 전 2.78%, 반등 후 2.68%였습니다. 이 범위에 가장 큰 가중치가 배정된 경우는 없었습니다. 시간대 전체 평균은 2.73%로 최근 기록에만 더 큰 비중을 줄 때 2.64%, 균등하게 줄 때 2.45%였습니다.

[전날 해당 시간대를 후보에서 빼면](results/diagnostics/remove_day.csv) 밤 11시대 포함률은 Split CP 18.75% → 18.75%, Rolling CP 26.56% → 20.83%, ResCP 3.44% → 1.67%였습니다. 두 기본 방법은 남은 표본 수로 순위를 다시 정했고 ResCP는 상태를 유지한 채 남은 후보의 가중치 합을 1로 맞췄습니다.

> 전날 기록이 일부 예측에 도움이 됐습니다. 하지만 두 기본 방법에서는 드문 오차가 폭을 결정할 순위까지 올라오지 못했고, ResCP에서도 전날 비슷한 시간에 특별히 높은 비중이 실리지는 않았습니다.

#### T2 첫 평가일의 잔차와 예측구간 경계 변화

T2 첫 평가일에 최근 1시간을 입력했습니다. ResCP는 초기값 0인 한 실행입니다. 각 행은 두 시간 전에 따로 낸 예측입니다.

**Table 17. T2의 잔차와 예측값에서 구간 경계까지의 거리** &nbsp; <a href="tables/table17_example.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 17 PDF"></a> <a href="tables/table17_example.csv"><img align="middle" src="assets/csv.svg" alt="Table 17 CSV"></a>

![T2의 잔차와 예측값에서 구간 경계까지의 거리](tables/table17_example.ko.svg)

23시에는 두 기본 방법 모두 절대오차가 16.48%p 수준 이상이었던 과거 기록이 3개씩이었습니다. ResCP가 전날 같은 시각에 준 비중은 0.44%였습니다. 23시 30분에는 실제 습도가 예측보다 0.81%p 높았고 ResCP는 예측값 아래로 4.00%p, 위로 0.22%p를 남겼습니다.

### 6. 반등 후 ResCP의 오차 선택과 구간 설정 방식 비교

앞에서 확인한 Split CP와 Rolling CP의 차이는 과거 기록을 교체한 결과입니다. ResCP는 기록에 가중치를 주고, 오차를 다시 뽑고, 위아래 여유도 다르게 정합니다. 저장한 320회 실행의 상하한을 재현한 뒤 [계산 과정 일부를 바꿔](replay_components.py) 차이를 확인했습니다.

![‘같은 반등 시점에서 구간 계산 방식을 바꾼 결과’ 비교 그림](figures/fig15_replay.svg)

**Fig. 15. 같은 반등 시점에서 구간 계산 방식을 바꾼 결과** &nbsp; <a href="figures/fig15_replay.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 15 PDF"></a> <a href="results/diagnostics/component.csv"><img align="middle" src="assets/csv.svg" alt="같은 반등 시점에서 구간 계산 방식을 바꾼 결과 CSV"></a>

**Table 18. ResCP 계산 방식에 따른 반등 후 예측 성능** &nbsp; <a href="tables/table18_variants.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 18 PDF"></a> <a href="tables/table18_variants.csv"><img align="middle" src="assets/csv.svg" alt="Table 18 CSV"></a>

![ResCP 계산 방식에 따른 반등 후 예측 성능](tables/table18_variants.ko.svg)

각 변경은 원래 ResCP에서 따로 출발했습니다. 효과를 더할 수 없습니다. 양쪽 5%를 제외하면 부호가 있는 잔차의 5번째와 95번째 백분위수를 쓰므로 SVR 예측값을 중심으로 대칭이 된다는 보장은 없습니다.

[초기값별](results/diagnostics/component_seed.csv) 반등 후 ResCP 포함률은 6.52%에서 7.61%였습니다. [전체 평가 기간](results/diagnostics/components_overall.csv)에서 같은 표본을 대칭 구간으로 바꾸면 포함률은 86.47%에서 90.09%로 올랐지만 폭은 3.89에서 5.40으로 늘고 점수는 11.85에서 12.19로 나빠졌습니다.

> 반등 후에는 유사도만 빼는 것보다 구간 위치나 폭을 바꿨을 때 차이가 컸습니다. 특히 폭을 그대로 두고 중심만 옮겨도 포함률이 20.44%p 올랐습니다. 그렇다고 하루 종일 대칭으로 만드는 편이 유리하지는 않았습니다.

### 7. T3 추가 평가 기간의 시간대별 포함률

처음 사용한 8일 이후부터 날짜를 하루씩 옮겨 가며 결측 없이 8일이 이어지는 구간을 찾았습니다. 한 번 선택한 기간은 다시 쓰지 않았습니다. T3에서만 두 구간이 남았습니다. 매번 처음 4일로 SVR을 다시 학습하고 2일씩 보정과 평가에 사용했습니다. [추가 96개 조건](results/diagnostics/repeat_periods.csv)은 기존 평균에서 제외했습니다.

**Table 19. T3 추가 평가 기간의 2시간 뒤 예측에 대한 시간대별 포함률** &nbsp; <a href="tables/table19_replication.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 19 PDF"></a> <a href="tables/table19_replication.csv"><img align="middle" src="assets/csv.svg" alt="Table 19 CSV"></a>

![T3 추가 평가 기간의 2시간 뒤 예측에 대한 시간대별 포함률](tables/table19_replication.ko.svg)

네 밤의 24개 시점에서 실제 습도가 세 방법의 하한보다 낮았습니다. 네 번 모두 [반등이 처음 확인된 시각](results/diagnostics/repeat_clock.csv)은 자정이었습니다. 자정 한 시점씩만 보면 두 기본 방법의 포함률은 날짜순으로 100%, 100%, 75%, 0%였고 ResCP는 5%, 100%, 5%, 0%였습니다.

> 추가 자료에서도 반등 전의 공통 실패가 반복됐습니다. 반면 밤 11시대에 반등한 날이 없어 그 시간대의 반등 후 순위까지 검증하지는 못했습니다. 시각만으로 묶으면 같은 밤 11시라도 저점에 머무는 날과 이미 반등한 날이 섞입니다.

### 분석 결과 해석 시 유의사항

이번 분석은 같은 시설의 자료에서 찾은 현상을 설명합니다. 조명이나 제어 장치가 하락을 일으켰는지는 확인하지 않았습니다. 반등 시각과 큰 오차 여부는 사후에 알 수 있으므로 이를 미리 알고 구간을 바꾸는 실험은 하지 않았습니다.

[재현 방법](#재현-방법)에서 분석 순서를 확인할 수 있습니다. [결과 폴더](results/diagnostics)에는 [시간대별 결과](results/diagnostics/by_hour.csv), [입력 길이와 예측 시간의 조합](results/diagnostics/matched.csv), [주기별 변경 실험](results/diagnostics/component_trial.csv), [주기별 가중치](results/diagnostics/weights_trial.csv), [초기값별 가중치](results/diagnostics/weights_seed.csv)도 있습니다.

## 선행연구와의 비교

같은 시설에서 네 재배 주기의 습도 예측을 비교하고, 그중 한 주기의 다른 기간에도 같은 현상이 나타나는지 확인했습니다. 아래에서는 그 결과를 기존 연구와 비교합니다.

### 전체 포함률과 시간대별 포함률의 차이

[온실 미기후의 확률 예측 연구](https://doi.org/10.3390/agriculture15232461)는 온도, 상대습도, 이산화탄소 농도를 예측하고 90% 예측구간의 포함률을 평가했습니다. [Bhatnagar 등의 ICML 연구](https://proceedings.mlr.press/v202/bhatnagar23a.html)는 전체 기간과 짧은 구간에서 예측 성능이 달라질 수 있다는 문제를 다뤘습니다.

그림 11에서는 세 방법 모두 습도가 30분 사이에 5%p 이상 떨어진 시점에서 포함률이 10%에도 못 미쳤습니다. 여기서 하락 시점은 **실제 습도를 확인한 뒤** 골랐습니다. 미리 정한 시간 구간의 성능을 평가하거나 전체 포함률을 검증하는 것과는 평가 대상이 다릅니다.

> 실내농장에서 습도가 크게 변할 때 구간을 얼마나 믿을 수 있는지 알려면 하루 평균과 함께 그 순간에 얼마나 자주, 얼마나 크게 벗어났는지도 봐야 합니다.

### 시간대와 오차 흐름의 유사도에 따른 과거 기록 선택

[Neglia 등의 ResCP](https://arxiv.org/abs/2510.05060v3)는 과거 오차의 흐름을 나타내는 상태가 현재와 비슷할수록 그 기록에 더 큰 가중치를 줍니다. [Nardone의 주기적 시계열 연구](https://arxiv.org/abs/2612.38862)는 같은 예측 오차를 시간대별로 묶을 때와 학습한 상태별로 묶을 때를 비교했습니다. 하루 중 오차가 커지는 시간이 일정했던 일부 자료에서는 시간대로 묶었을 때 Winkler 점수가 더 낮았습니다.

이번 실험에서 ResCP가 전날 같은 시각 전후 30분에 준 비중은 평균 2.73%였습니다. 그 기록을 뺐을 때 밤 11시대 포함률은 Rolling CP와 ResCP에서 낮아졌고 Split CP에서는 같았습니다. 전날 기록을 빼 본 실험만으로 그 기록에 더 큰 가중치를 주면 성능이 좋아질지는 알 수 없습니다.

### 오차 확인 시점과 예측구간 조정 시점

[Wang과 Hyndman의 다단계 예측 연구](https://arxiv.org/abs/2410.13115)는 예측한 시간이 지나야 오차를 알 수 있다는 점과 여러 시점의 오차가 서로 연관된다는 점을 함께 다룹니다. 그림 13에서 ResCP는 하락을 확인한 뒤 새로 내놓는 구간을 빠르게 넓혔습니다. 이미 두 시간 전에 내놓은 구간은 그대로였습니다.

> 오차를 확인한 뒤 얼마나 빨리 구간을 넓혔는지와 하락이 일어난 순간을 미리 포함했는지는 서로 다른 질문입니다.

### 예측구간의 폭과 위치에 따른 이탈 방향

[Cuonzo와 Deliu의 연구](https://arxiv.org/abs/2606.18199)는 하한 아래와 상한 위로 벗어날 확률을 따로 조정합니다. [Jin 등의 연구](https://arxiv.org/abs/2608.10553)는 유사한 과거 오차를 골라 비대칭 구간을 만든 뒤 남은 오차를 보정합니다. 과거 기록의 선택과 구간을 정하는 방식을 따로 살펴볼 근거가 됩니다.

그림 14에서 반등 후 하한 이탈률은 세 방법 모두 8.70%였지만 상한 이탈률은 35.87%에서 84.13%까지 달랐습니다. 그림 15에서 ResCP의 폭을 유지하고 중심만 옮겨도 포함률이 20.44%p 올랐습니다. 이 결과는 해당 시점의 구간 위치가 영향을 줬다는 뜻입니다. 위 논문들의 방법을 이 데이터에 적용해 검증한 결과는 아닙니다.

위 비교는 온실 습도 예측과 시계열 등각예측을 다룬 논문을 중심으로 정리했습니다. arXiv 링크는 공개 원고를 기준으로 했습니다. 검토한 논문에서 이번 실내농장과 같은 조건으로 세 방법의 하락과 반등을 비교한 결과까지 확인하지는 못했습니다.

## 연구 결과와 한계

**전체 포함률이 목표인 90%에 가장 가까웠던 Rolling CP도 밤 11시대에 습도가 반등하기 전 25개 시점을 모두 놓쳤습니다.** Split CP와 ResCP도 마찬가지였습니다. 세 방법이 모두 놓쳤다고 해서 실제 습도와 하한 사이의 거리까지 같았던 것은 아닙니다.

**Table 20. 세 기법의 전체 성능과 반등 전후 구간 이탈** &nbsp; <a href="tables/table20_summary.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 20 PDF"></a> <a href="tables/table20_summary.csv"><img align="middle" src="assets/csv.svg" alt="Table 20 CSV"></a>

![세 기법의 전체 성능과 반등 전후 구간 이탈](tables/table20_summary.ko.svg)

위 두 행은 [전체 192개 조건](results/interval_summary.csv)의 결과입니다. 아래 두 행은 [밤 11시대의 2시간 뒤 예측](results/diagnostics/phase.csv)만 비교했습니다. 반등 전에는 25개 시점 모두 하한 아래로 벗어나서 평균 이탈 거리도 표에 함께 적었습니다. 이 거리는 CSV의 평균 이탈 벌점인 `penalty`를 20으로 나눈 값입니다. 반등 후에는 23개 시점을 평가했습니다.

### 보정 기법별 주요 결과

- **Split CP**는 처음 정한 폭을 유지했습니다. 반등 전에는 세 방법 중 폭이 가장 넓어 하한을 벗어난 거리가 가장 짧았습니다. 반면 T4에서는 보정 기간보다 평가 기간에 큰 오차가 늘면서 전체 포함률이 84.26%에 그쳤습니다.
- **Rolling CP**는 최근 오차를 반영하면서 T4의 포함률을 88.00%로 높였습니다. T1에서는 폭이 줄고 포함률이 91.30%에서 88.47%로 떨어졌습니다. 반등 후 평균 포함률은 가장 높았지만 T2에서는 Split CP가 앞섰고 T3에서는 두 방법이 같았습니다.
- **ResCP**는 전체 평균 폭이 가장 좁았고 하락을 확인한 뒤 새로 내는 구간도 빠르게 넓혔습니다. 반등 후에는 예측값 위로 평균 1.25%p만 남겼습니다. 폭을 유지하고 중심만 SVR 예측값으로 옮겨도 포함률이 7.17%에서 27.61%로 올랐습니다.

> 이 시설에서 습도 하락에 얼마나 대비할 수 있었는지 보려면 실제값이 하한보다 얼마나 더 낮았는지도 살펴봐야 합니다. 세 방법의 포함률이 모두 0%였던 구간에서도 평균 이탈 거리는 최대 2.56%p 차이가 났습니다.

### 추가 평가 결과와 한계

같은 시설의 T3에서 추가로 확인한 네 밤에도 밤 11시대 24개 시점 모두 실제 습도가 세 방법의 하한보다 낮았습니다. 다만 네 밤 모두 자정에 처음 반등했습니다. **반등 전의 공통 실패는 다시 관찰했지만, 밤 11시대 반등 후의 성능 순위는 추가 자료로 확인하지 못했습니다.**

이번 결과는 한 시설의 네 재배 주기와 같은 SVR 예측값을 사용한 비교입니다. 연속된 10분 측정값에는 같은 하락이 여러 번 포함될 수 있습니다. 25개 시점이 서로 다른 25번의 하락을 뜻하지 않습니다. 실제 습도를 보고 나눈 구간의 포함률만으로 다른 시설이나 다른 예측 모델에서의 성능을 판단하기는 어렵습니다.

## 후속 연구 질문

> **2시간 뒤 습도를 예측할 때, 평소의 구간 폭을 유지하면서 드물게 반복되는 급격한 하락에서 실제 습도가 하한을 벗어나는 거리를 줄일 수 있을까요?**

두 기본 방법에서는 비슷한 크기의 과거 오차가 있어도 폭을 바꿀 만큼 자주 나타나지 않았습니다. ResCP에서도 전날 같은 시각의 기록이 차지한 비중은 평균 0.41%였습니다. 이 기록을 예측 당시에 어떻게 활용할 수 있는지가 후속 연구의 출발점입니다.

후속 연구에서는 예측할 때 이미 확인한 정보만 사용하고, 하락 때 하한을 벗어난 거리와 빈도를 함께 비교합니다. 구간을 계속 넓히거나 아래로 옮겨서 생긴 효과인지 확인하려면 평소의 평균 폭과 반등 후 상한 이탈률도 함께 봐야 합니다. 새 기법 설계와 다른 시설에서의 검증은 후속 연구에서 다룹니다.

## 재현 방법

**Python 3.12** 환경에서 저장소의 최상위 폴더를 열고 아래 명령을 실행해 주세요.

```sh
python -m pip install pandas==3.1.2
python inspect_data.py
python make_windows.py
```

원본 데이터를 자동으로 내려받고 `data/windows/`에 학습, 보정, 평가용 CSV 파일 12개를 만듭니다.

모델 선정 과정을 확인하고 64개 조건의 예측값과 오차를 생성하려면 아래 명령을 이어서 실행해 주세요.

```sh
python -m pip install scikit-learn==1.10.0 lightgbm==4.7.0
python validate_models.py
python predict_svr.py
```

예측구간을 계산하고 결과를 검증하려면 다음 명령을 실행해 주세요. 전체 실험 기록은 로컬에 약 1.3GB가 필요합니다.

```sh
python run_intervals.py
python check_intervals.py
```

검증 코드는 미래의 실제값을 바꿔도 이전 예측구간이 달라지지 않는지 확인합니다. 저장된 가중치와 오차를 사용해 구간을 다시 계산하고, 각 방법의 성능 지표도 대조합니다.

기존 예측 기록을 이용해 세 방법의 차이를 분석하고, 추가 기간의 예측과 그림 15개, 표 23개를 다시 만들 수 있습니다.

```sh
python -m pip install matplotlib==3.11.2
python diagnose_intervals.py
python replay_components.py
python repeat_periods.py
python make_figures.py
python plot_intervals.py
python plot_diagnostics.py
python plot_workflow.py
python make_tables.py
```

`figures/`에는 그림이, `tables/`에는 표가 저장됩니다. 세부 수치는 `results/`의 CSV 파일에서 확인할 수 있습니다. 표의 한글 SVG를 다시 만들려면 맑은 고딕이나 Noto Sans KR 같은 한글 글꼴이 필요합니다. 그림 아래와 표 위의 PDF 아이콘을 누르면 번호와 영문 제목이 포함된 파일을 열 수 있습니다. 그림 2의 원본 시계열은 전처리 후 `data/` 폴더의 주기별 10분 평균 파일에서 확인할 수 있습니다.

<details>
<summary>결과 파일 안내</summary>

**Table 21. 실험 결과 파일과 주요 내용** &nbsp; <a href="tables/table21_files.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 21 PDF"></a>

![실험 결과 파일과 주요 내용](tables/table21_files.ko.svg)

<details>
<summary>CSV 파일 바로가기</summary>

[interval_summary.csv](results/interval_summary.csv) | [interval_conditions.csv](results/interval_conditions.csv) | [interval_runs.csv](results/interval_runs.csv) | [interval_horizons.csv](results/interval_horizons.csv) | [interval_grid.csv](results/interval_grid.csv) | [interval_trials.csv](results/interval_trials.csv) | [rescp_seeds.csv](results/rescp_seeds.csv) | [rescp_pairs.csv](results/rescp_pairs.csv) | [interval_night_trials.csv](results/interval_night_trials.csv) | [interval_by_time.csv](results/interval_by_time.csv) | [model_selection.csv](results/model_selection.csv) | [svr_metrics.csv](results/svr_metrics.csv) | [input_horizon.csv](results/input_horizon.csv) | [error_direction.csv](results/error_direction.csv) | [error_quantiles.csv](results/error_quantiles.csv) | [acf_by_condition.csv](results/acf_by_condition.csv) | [hourly_errors.csv](results/hourly_errors.csv) | [acf_mean.csv](results/acf_mean.csv) | [acf_grid.csv](results/acf_grid.csv)

</details>

시간대별 파일의 `all`은 각 예측 시간에 사용 가능한 모든 측정 시점, `shared`는 네 가지 예측 시간에 공통인 측정 시점만 사용합니다. `below_pct`는 실제값이 하한보다 낮았던 비율이고 `above_pct`는 상한보다 높았던 비율입니다. 두 기본 방법의 시드는 `-1`로 표시했습니다.

ResCP 상세 파일의 `states`는 예측을 내놓을 당시의 상태입니다. `past`는 과거 기록의 행 번호이고 `draws`는 그 안에서 뽑힌 위치입니다. `origin`과 `target_time`으로 과거 기록의 시각을 확인할 수 있습니다.

CSV에서 `lookback`과 `horizon`의 단위는 10분입니다. `horizon_minutes`와 `lag_minutes`의 단위는 분입니다.

상세 파일에서 `origin`은 예측한 시각이고 `target_time`은 실제값을 확인한 시각입니다. `residual`은 실제값에서 예측값을 뺀 값입니다. 양수이면 실제 습도가 예측보다 높았습니다.

</details>

## 라이선스

**Table 22. 연구 자료와 코드의 라이선스** &nbsp; <a href="tables/table22_licenses.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 22 PDF"></a> &nbsp; [MIT](LICENSE-MIT) | [CC BY 4.0](LICENSE-CC-BY-4.0)

![연구 자료와 코드의 라이선스](tables/table22_licenses.ko.svg)

연구 자료를 재사용할 때는 [SeungMin Lee의 이 저장소](https://github.com/lsngmin/indoor-climate-cp)와 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)을 출처로 표시하고, 수정했다면 변경 사항을 밝혀 주세요.

원본 데이터는 Jean Pompeo가 2023년에 [Mendeley Data에 공개한 자료](https://doi.org/10.17632/rmvgvkg8vn.1)입니다. 원저자의 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이 적용됩니다. 이 연구에서는 상대습도 측정값을 10분 단위로 평균 낸 뒤 재배 주기별로 구간을 골라 분석했습니다.

ResCP 구현에 참고한 [Roberto Neglia의 공식 코드](https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f)는 MIT로 공개돼 있습니다. [원 저작권 고지와 라이선스](third-party/ResCP-LICENSE.txt)를 함께 제공합니다.
