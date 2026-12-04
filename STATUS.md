# 현재 진행 상태

## 상태

**MVP 구현 및 로컬 검증 완료**

KolektorSDD를 이용한 학습·평가 파이프라인과 FastAPI 웹앱을 구현했다. Windows 11 / Python 3.13 로컬 환경에서 모델을 학습하고, 테스트와 브라우저 스모크 테스트를 수행했다.

## 데이터·모델 결과

- 데이터: `data/KolektorSDD/`, kos01~kos50
- JPG 399장, 대응 마스크 399장; 정상 347장, 불량 52장
- 마스크에 0보다 큰 픽셀이 하나라도 있으면 불량(1), 아니면 정상(0)
- 분할: 학습 30그룹/239장, 검증 10그룹/80장, 시험 10그룹/80장; 그룹 중복 없음
- 학습 scaler fit 표본은 학습 세트의 239장으로 한정
- 시험 80장 지표: 정확도 90.0%, 불량 정밀도 66.7%, 불량 재현율 40.0%
- 혼동행렬(실제 행·예측 열, 정상/불량 순): `[[68, 2], [6, 4]]`
- 시험 불량 10장 중 4장만 검출했다. 생산 판정에 사용하지 않는다.
- 오분류 8건: 불량 6건을 정상으로 놓쳤고 정상 2건을 불량으로 판정했다. 전체 사례의 경로·정답·예측·모델 점수는 [artifacts/evaluation.json](./artifacts/evaluation.json)에 기록했다.
- 화면과 보고서에는 모델 점수를 0~1 분류기 출력값으로 표시한다. 정확도나 보정된 실제 불량 확률로 표시하지 않는다.
- 재학습 메타데이터에 Python, NumPy, Pillow, joblib, scikit-image, scikit-learn 버전이 기록됨
- 학습 당시 전처리·추론 코드는 [artifacts/vision.py](./artifacts/vision.py)에 복사 저장했다.

주요 산출물은 [artifacts/](./artifacts/)와 [deployment_samples/](./deployment_samples/)에 있다. 배포 샘플은 사전 선택한 JPG 4장만 포함하며 마스크는 없다.

## 로컬 검증

- `.\.venv\Scripts\python.exe -m pytest -q` — **16 passed**
- 브라우저에서 이미지 업로드·고정 시험 샘플 판정, 연습 초안 생성, 초안 수정, Word 요청 흐름 확인
- Gemini 실제 생성 버튼을 판정 결과 전에도 누를 수 있도록 하고, 클릭 시 검사/키 입력 부족 사유를 안내하는 동작을 브라우저에서 확인
- 가상 카메라 320×240 프레임에서 촬영 이미지 미리보기 로드와 촬영 후 MediaStreamTrack `ended` 상태 확인
- 서버는 업로드를 4 MiB 이하로 제한하며, 브라우저 표시 제한도 동일하게 맞춤
- DOCX API 생성 및 내용/키 미포함 테스트 통과
- Gemini 연동은 mock으로 키 헤더·텍스트만 전송·오류 비노출을 검증했으며 실제 사용자 키로 호출하지 않음
- 갱신된 앱과 `/api/status`, `/api/samples`를 `http://127.0.0.1:8765`에서 확인함

## 보안·배포 제한

- 업로드 이미지는 서버 메모리에서만 처리하며 저장하지 않는다.
- Gemini로는 검사 결과·제품명·메모만 전송한다. 키는 브라우저 메모리에서 요청 헤더로만 사용한다.
- `.gitignore`와 `.vercelignore`에 전체 학습 데이터 및 로컬 전용 파일 제외 규칙을 설정했다.
- GitHub `main`에 배포 파일 구조를 반영한 커밋 `e9cdf95`를 push했다.
- `vercel.json`에서 FastAPI 프레임워크를 지정하고, Vercel 설치에 사용되는 `pyproject.toml` 의존성을 기존 `requirements.txt`와 일치시켰다.
- `c135615` production 배포 완료: [visionapp-murex.vercel.app](https://visionapp-murex.vercel.app/)의 홈, `/api/status`, `/api/samples` 응답이 정상이다. 고정 샘플 JPG 응답과 실제 모델 예측도 확인했다.
- Vercel 리소스 분석에서 Python 3.13 함수 번들은 **52.4 MB**로 확인했다(표준 500 MB 미만). 정적 파일 3개가 별도로 배포됐다.
- 실제 카메라 장치·권한과 실제 Gemini API 호출도 미검증이다.

## 실행

프로젝트 루트에서 PowerShell로 실행한다. 자세한 내용은 [README.md](./README.md)를 참고한다.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

기본 주소는 `http://127.0.0.1:8000`이다. 모델 재학습 후 이미 실행 중인 서버는 재시작해야 한다.

## 교육용 주의

작은 KolektorSDD 금속 표면 표본으로 만든 교육용 기준선이며, 다른 제품이나 생산 환경의 품질을 보증하지 않는다. 특히 불량 재현율이 낮으므로 점수를 품질 보증으로 해석하지 않는다.
