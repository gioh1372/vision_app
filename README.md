# 표면검사 스튜디오

KolektorSDD 금속 표면 JPG와 정답 마스크로 HOG+밝기 특징 기반 CPU 분류기를 학습하고, FastAPI 웹앱에서 이미지를 판정하는 교육용 MVP입니다.

> **교육용 한계:** 작은 KolektorSDD 표본으로 학습한 모델입니다. 임의 제품의 품질을 보증하거나 생산 판정을 대체하지 않습니다.

## Windows 11 / Python 3.13 로컬 실행

프로젝트 루트에서 PowerShell을 엽니다. 가상환경을 활성화하지 않아도 아래처럼 해당 Python을 직접 실행할 수 있습니다.

### 1. 최초 설치

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### 2. 모델 학습·평가

모델이 없거나 데이터/학습 설정을 변경한 경우 실행합니다. 학습은 CPU에서 수행합니다.

```powershell
.\.venv\Scripts\python.exe train.py
```

학습이 끝나면 `artifacts/`에 모델, 학습 시점의 전처리 코드(`vision.py` 사본), 전처리 규격, 그룹 분할, 실제 시험 평가와 오분류 사례가 저장됩니다. 고정 샘플은 시험 경로 순서로 예측 전에 선정합니다.

### 3. 웹앱 실행

학습과 별도 단계입니다. 앱을 실행할 때 모델을 다시 학습하지 않습니다. 새 PowerShell 터미널에서 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다. PC 카메라는 localhost에서 사용할 수 있습니다. `data/KolektorSDD/kosXX/` 안의 JPG와 같은 기본 이름의 `_label.bmp`가 필요합니다. 누락되거나 손상된 짝이 있으면 학습을 중단하고 오류를 표시합니다.

업로드는 JPG/PNG/WEBP, 파일당 최대 4 MB입니다. 이 제한은 서버에서 실제 파일 형식과 해상도도 함께 검사합니다.

테스트와 간단한 API 상태 확인:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Invoke-RestMethod http://127.0.0.1:8000/api/status
```

학습이 성공하면 `artifacts/`에 모델, 전처리 코드 사본·규격, 그룹 분할, 실제 시험 지표와 오분류 기록이 생성되고 `deployment_samples/`에는 정답별로 사전에 고정한 시험 JPG 4개와 manifest가 저장됩니다. 고정 샘플을 고르는 규칙은 정답별 시험 경로 정렬이며, 예측 결과를 기준으로 선택하지 않습니다.

재학습을 한 뒤 이미 실행 중인 서버가 예전 모델을 메모리에 캐시했으면 서버를 재시작합니다.

## 모델·평가 규칙

- 정답: 마스크 픽셀 중 하나라도 `> 0`이면 불량(1), 모두 0이면 정상(0)
- 분할: `kosXX` 그룹 단위, seed `42`, 학습/검증/시험 그룹을 겹치지 않게 배정
- 특징: 공용 그레이스케일 전처리 + HOG + 밝기 histogram/통계
- 분류: `StandardScaler`(학습 표본만 fit) + `LogisticRegression(class_weight="balanced")`
- 임계값: 검증 데이터 F1 최대화, 동률이면 불량 재현율 우선
- 최종 지표: 미사용 시험 분할에서 정확도, 불량 정밀도·재현율, 혼동행렬 및 오분류 이미지 경로/정답/예측을 계산·저장
- 화면의 불량 점수는 분류기 점수이며, 보정된 실제 불량 확률이나 정확도가 아닙니다.
- 업로드 추론에는 사진만 사용하고 정답 마스크는 열지 않습니다.

시험 세트가 작고 각 그룹의 표본이 제한적이므로 수치의 불확실성이 큽니다. 시험 결과는 교육용 평가이며 생산 품질을 보증하지 않습니다.

## Gemini 보고 초안

Gemini 실제 생성은 이미지 판정 후 사용할 수 있습니다. 키가 없어도 버튼을 누르면 필요한 단계 안내를 표시합니다. 사용자가 입력한 키는 브라우저 메모리에서 요청 헤더로만 전달하며 파일·브라우저 저장소·로그·보고서에 저장하지 않습니다. 앱은 검사 결과·제품명·메모만 전송하고 이미지/마스크는 보내지 않습니다. 키를 입력한 뒤 실제 생성 전 확인 대화상자에서 데이터 전송에 동의해야 합니다.

Google 공식 문서(2026-12-04 확인)에 따르면 `gemini-3.5-flash-lite`는 Stable이며, 무료 티어 Standard 입력/출력 토큰은 무료로 표시됩니다. 무료 티어 내용은 Google 제품 개선에 사용될 수 있고, 요청 한도는 프로젝트별로 달라집니다. 민감한 제품 정보는 입력하지 말고, 사용자의 AI Studio에서 현재 한도를 확인하세요. 호출 실패 시 성공 응답이나 연습 초안으로 대체하지 않습니다.

## GitHub / Vercel 배포 안내

1. `.\.venv\Scripts\python.exe train.py`로 모델과 배포 샘플을 생성합니다. 배포에는 `artifacts/model.joblib`, `artifacts/vision.py`, `artifacts/preprocessing.json`, `artifacts/evaluation.json`, `deployment_samples/`가 필요합니다.
2. GitHub 저장소에 소스와 위의 배포 아티팩트만 올립니다. `.gitignore`는 `data/` 전체와 로컬 split/label/metadata를 제외합니다. `git status --ignored` 및 배포 파일 목록을 확인하고 전체 JPG/마스크가 staged가 아닌지 확인합니다.
3. Vercel에서 GitHub 저장소를 import합니다. Python/FastAPI 자동 감지와 `pyproject.toml`의 `app:app` entrypoint를 사용합니다. 전체 학습 데이터는 `.vercelignore` 및 function `excludeFiles`에서 제외됩니다.
4. 배포가 실제로 성공하는지 확인하고, Functions 분석 결과의 **비압축 크기 500 MB 이하**를 확인합니다. Google 문서의 Python Function 표준 제한은 500 MB이며 Hobby 최대 실행 시간은 300초입니다. `vercel.json`의 60초는 함수 설정값이며 계정별 상한을 늘리지 않습니다.
5. HTTPS 배포 URL에서 업로드·카메라 권한·모델 추론·보고서 생성 흐름을 재확인합니다. Vercel Function에는 업로드 파일을 쓰지 않으며 임시 메모리에서만 처리합니다.

공식 문서:

- [Vercel Python Runtime](https://vercel.com/docs/functions/runtimes/python)
- [Vercel FastAPI 배포](https://vercel.com/docs/frameworks/backend/fastapi)
- [Vercel Function 제한](https://vercel.com/docs/functions/limitations)
- [Gemini 3.5 Flash-Lite 모델·가격](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
- [Gemini GenerateContent API](https://ai.google.dev/api/generate-content/generate-content)
