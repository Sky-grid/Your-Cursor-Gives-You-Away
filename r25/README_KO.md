# 데스크톱에서 논문 검증 3단계 실행하기

**Windows 권장 시작 파일은 START_HERE.cmd입니다.** 이 파일을 더블클릭하면 한국어 메뉴가 열립니다. 메뉴 3 또는 4에서 RUN을 직접 입력할 때 실제 계산을 시작합니다. 원래 R25_home_PC.zip으로 이미 1단계를 완료했다면 바로 아래 ‘기존 결과가 있는 경우’를 보세요.

| 순서 | 실행 내용 | 결과 |
|---|---|---|
| 1 | 네 모델 R₂₅, 세 동점 배점, 참가자 5,000회 재표집 | tables/R25.csv |
| 2 | 전체 자료, 학습 참가자, 등록 갤러리로 표준화한 LDA 비교 | sensitivity_tables/lda_paired.csv |
| 3 | 네 모델이 동일한 등록 이동과 프로브를 받아 과제 간 평가. 블록 분리 및 통합 모두 비교 | sensitivity_tables/cross_paired.csv |

모두 끝나면 **RESULTS_FOR_PAPER.zip** 하나를 논문 수정 대화에 전달하세요. 안에 사람이 먼저 읽을 REPORT_KO.md와 상세 CSV, 검산 결과가 있습니다. 1단계의 COMPLETE는 중간 메시지입니다. 최종 성공 메시지는 **ALL THREE COMPLETE**입니다.

## 두 배포본 중 하나만 선택하세요

- **R25_PC_3steps_with_data.zip**은 PC 이동용입니다. 본인이 보유한 원자료 ZIP을 그대로 포함합니다. 외부 압축만 풀고 2번의 복사 절차를 건너뜁니다. 이 파일은 비공개로 보관하고 다른 사람에게 전송하지 마세요.
- **R25_PC_3steps_code.zip**은 원자료를 제외한 경량판입니다. 집에 원자료가 있거나 이전 계산을 재사용할 때 적합합니다. 양쪽의 코드는 같습니다. Python 환경과 라이브러리는 첫 실행 시 PC에서 준비합니다.
- 분석을 마친 후 논문 수정용으로는 **RESULTS_FOR_PAPER.zip**만 사용하세요.

## Windows에서 처음부터 실행하는 경우

1. 쓰기 가능한 로컬 경로에 이 실행 ZIP을 모두 풉니다. 예시는 D:\CursorCheck 입니다. ZIP 탐색기 안에서 직접 실행하지 마세요. 원자료와 계산 중간 파일은 클라우드 동기화 폴더 밖에 두는 편이 좋습니다.
2. Mac에 있는 **mouseandtouchinput-master.zip** 원본을 별도로 복사합니다. 원자료 압축은 그대로 유지합니다. START_HERE.cmd 옆에 두면 자동으로 찾습니다. 다른 폴더라면 메뉴에서 경로를 지정합니다. 원자료의 SHA-256이 다르면 계산을 중단합니다.
3. 64비트 Python 3.13과 Python Launcher가 있는 환경에서 START_HERE.cmd를 엽니다. 1번은 이 폴더에 .venv를 만들고 필수 패키지를 설치합니다. CPU라면 이어서 기본 PyTorch 설치를 고릅니다. 설치 단계에는 인터넷 연결이 필요합니다.
4. NVIDIA GPU라면 1번 안에서 ‘NVIDIA GPU용 PyTorch를 직접 설치’를 선택하고 [PyTorch 설치 선택기](https://pytorch.org/get-started/locally/)에서 본인의 환경에 맞는 설치 명령을 사용하세요. PowerShell에서 이 폴더로 이동한 다음 표시된 명령의 pip install 부분을 .\.venv\Scripts\python.exe -m pip install 로 바꾸고 나머지 옵션은 유지합니다.
5. 메뉴 **2**를 실행합니다. GPU가 필수라면 cuda를 지정하세요. auto는 가속기 사용이 불가능할 때 CPU를 사용할 수 있습니다. CHECKS PASSED와 실제 장치 이름을 확인합니다. 점검은 원자료 해시를 읽고 합성 자료로 검사합니다.
6. 메뉴 **3**에서 같은 장치를 선택하고 RUN을 입력합니다. 자동으로 세 단계가 차례로 실행됩니다. 장시간 실행 중에는 PC의 절전 모드에 주의하세요. 폴더에 다른 프로세스를 중복 실행하지 마세요.

첫 계산은 기존 논문 21개 조건 중 **핵심 6개**를 대상으로 합니다. Raw, 4 Hz, 1 Hz, K=0 균일 시각, K=2, K=0 원래 시각입니다. 분석 2와 3에서 같은 여섯 조건을 사용합니다. 나머지 15개 조건과 클릭 실험은 포함하지 않습니다. 기본 1단계는 120개 모형·조건·분할 작업이고, 뒤의 두 단계는 각 30개 조건·분할 묶음입니다. 추가 단계는 FCN과 신경 인코더를 재학습하지 않습니다. 대신 일부 특징을 다시 만들고 LDA 및 CCS를 적합하므로 CPU 시간과 저장 공간이 더 필요합니다.

## 기존 결과가 있는 경우

- **기존 R25_home_PC로 완주한 경우**에는 새 ZIP을 다른 폴더에 풉니다. 메뉴 **4**를 고르고 기존 run_manifest.json, private, tables가 있는 폴더를 지정합니다. 본인이 만든 신뢰할 수 있는 기존 실행만 지정하세요. 기존 폴더에 .venv가 있다면 해당 환경으로 실행할 수 있습니다. 새 폴더에 추가 결과가 저장됩니다. 기존 폴더에 덮어쓸 필요가 없습니다.
- 이전 패키지의 core, extended, full 완주 결과 모두 재사용할 수 있습니다. 앞 두 모델의 표와 신경망의 가중치, 원자료에서 추출한 창, 5분할 결과가 남아 있어야 합니다. 기존 실행의 장치와 라이브러리 버전을 유지하세요. 재사용 모드에는 별도 원자료 ZIP이 필요하지 않습니다.
- **구버전으로 아직 실행 중이면** 해당 폴더에서 먼저 기존 계산을 완료한 후 메뉴 4를 이용합니다. 원자료에 접근할 수 없다면 개별 점수와 가중치가 없는 집계 CSV만으로는 2·3단계를 재현할 수 없습니다. Mac에서 일부만 계산한 120/175건은 완주한 core 결과와 다릅니다.
- **새 패키지로 시작한 계산을 재개**할 때는 원래 고른 메뉴 3 또는 4를 다시 선택하고 같은 위치와 장치를 지정합니다. 완료된 분할 묶음은 건너뜁니다. Ctrl+C로 중단한 분할은 일부 작업이 다시 계산될 수 있습니다.

## 명령줄을 선호하는 경우

Python 환경이 준비된 경우 다음과 같이 실행합니다. 명령 실행 전에 압축을 푼 폴더로 이동합니다. CPU라면 cuda 대신 cpu를 사용합니다.

~~~powershell
Set-Location 'D:\CursorCheck'
$python = '.\.venv\Scripts\python.exe'
$zip = 'D:\data\mouseandtouchinput-master.zip'
& $python run_all.py --check --zip $zip --device cuda
& $python run_all.py --run --zip $zip --device cuda
~~~

기존 완료 폴더를 이용할 때는 아래 방식만 사용합니다.

~~~powershell
Set-Location 'D:\CursorCheck'
$old = 'D:\R25'
$python = 'D:\R25\.venv\Scripts\python.exe'
& $python run_all.py --check --reuse $old
& $python run_all.py --run --reuse $old
~~~

단계 1의 추가 실험이 꼭 필요한 경우에만 새 실행에 --plan extended 또는 --plan full을 붙입니다. full은 Fig. 3 전처리 실험까지 포함하며 21개 조건 전부를 재학습하는 옵션은 아닙니다. 단계 2·3은 어느 경우든 위 여섯 조건으로 고정됩니다. 원래 run_r25.py를 단독으로 실행하면 1단계까지만 실행됩니다.

Linux에서는 같은 폴더에서 python3.13 -m venv .venv 명령으로 환경을 만들고 .venv/bin/python -m pip install -r requirements.txt 및 환경에 맞는 PyTorch 설치를 마칩니다. 이후 .venv/bin/python run_all.py --check --zip /path/to/mouseandtouchinput-master.zip --device cpu 와 같은 방식으로 실행하고, 점검 후 --check를 --run으로 바꿉니다.

## 진행 상황과 문제 해결

- 1단계는 logs 폴더, tables/progress.csv로 확인합니다. 첫 모델에 시간이 걸릴 수 있습니다. 2·3단계는 콘솔과 sensitivity_tables/progress_extra.csv로 확인합니다. 분할마다 갱신하며 전체 60개입니다.
- 기존 자료의 위치·모델·코드 해시 등이 달라지면 기존 결과와 섞이지 않도록 중단합니다. 입력이 변경됐다면 새 실행 폴더를 사용하세요. 이전 중간 파일을 임의로 지우거나 옮기지 마세요.
- Windows에서 PermissionError가 나면 실행 중인 다른 분석과 Excel에서 열어 둔 CSV를 확인합니다. 설치 오류가 나면 Python 버전, 선택한 .venv와 torch 설치를 확인합니다. CUDA를 지정했는데 사용할 수 없으면 자동으로 CPU로 바꾸지 않습니다.
- 완료 후 표만 다시 만들려면 같은 환경에서 run_all.py --summary를 실행합니다. 메뉴 4였다면 --reuse 경로도 붙입니다. 미완료 상태라면 --run으로 재개합니다.
- 결과는 이 PC에서만 계산됩니다. **아무것도 자동 전송하지 않습니다.** private, private_extra, .venv, 원자료, 가중치, 로그는 공유 대상에서 제외합니다. 결과 압축은 지정된 집계 표와 실행 정보만 포함합니다.
- 분석 정의와 비교 방향은 METHODS_KO.md, 1단계의 세부 사항은 R25_protocol_KO.md와 R25_original_README_KO.md에 있습니다. R25_Methods_EN.md는 1단계 영문 초안입니다.
