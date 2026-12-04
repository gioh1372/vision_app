"use strict";

const imageInput = document.querySelector("#imageInput");
const sampleSelect = document.querySelector("#sampleSelect");
const uploadZone = document.querySelector("#uploadZone");
const previewWrap = document.querySelector("#previewWrap");
const imagePreview = document.querySelector("#imagePreview");
const predictButton = document.querySelector("#predictButton");
const inspectionMessage = document.querySelector("#inspectionMessage");
const cameraVideo = document.querySelector("#cameraVideo");
const cameraOpen = document.querySelector("#cameraOpen");
const cameraCapture = document.querySelector("#cameraCapture");
const cameraClose = document.querySelector("#cameraClose");
const reportMessage = document.querySelector("#reportMessage");
const practiceButton = document.querySelector("#practiceDraft");
const geminiButton = document.querySelector("#geminiDraft");
const draftText = document.querySelector("#draftText");
const downloadButton = document.querySelector("#downloadReport");

let selectedFile = null;
let selectedSampleId = "";
let previewObjectUrl = "";
let latestResult = null;
let draftSource = "practice";
let cameraStream = null;
let cameraGeneration = 0;

function setMessage(element, message, isError = false) {
  element.textContent = message;
  element.classList.toggle("message-error", isError);
}

function clearResult() {
  latestResult = null;
  document.querySelector("#resultContent").hidden = true;
  document.querySelector("#emptyResult").hidden = false;
  practiceButton.disabled = true;
  geminiButton.disabled = false;
  downloadButton.disabled = true;
}

function updateInputState() {
  const hasInput = Boolean(selectedFile || selectedSampleId);
  predictButton.disabled = !hasInput;
  clearResult();
  setMessage(inspectionMessage, "");
}

function showPreview(url, alt) {
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = "";
  imagePreview.src = url;
  imagePreview.alt = alt;
  previewWrap.hidden = false;
}

function selectFile(file) {
  if (!file) return;
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    setMessage(inspectionMessage, "JPG, PNG, WEBP 이미지 파일만 선택할 수 있습니다.", true);
    return;
  }
  if (file.size > 4 * 1024 * 1024) {
    setMessage(inspectionMessage, "파일 크기는 4 MB 이하만 허용됩니다.", true);
    return;
  }
  selectedFile = file;
  selectedSampleId = "";
  sampleSelect.value = "";
  const objectUrl = URL.createObjectURL(file);
  showPreview(objectUrl, "검사할 원본 이미지");
  previewObjectUrl = objectUrl;
  updateInputState();
}

async function loadStatus() {
  const statusLabel = document.querySelector("#modelStatus");
  const dot = document.querySelector("#statusDot");
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const status = await response.json();
    if (!response.ok) throw new Error(status.detail || "모델 상태를 확인하지 못했습니다.");
    if (!status.model_ready) {
      statusLabel.textContent = status.message;
      dot.classList.add("error");
      return;
    }
    statusLabel.textContent = "실제 학습 모델 사용 가능";
    dot.classList.add("ready");
    const metrics = status.metrics;
    if (metrics) {
      document.querySelector("#modelMetrics").textContent =
        `시험 정확도 ${(metrics.accuracy * 100).toFixed(1)}% · n=${metrics.sample_count}`;
      document.querySelector("#metricsPanel").hidden = false;
      document.querySelector("#accuracyMetric").textContent =
        `${(metrics.accuracy * 100).toFixed(1)}%`;
      document.querySelector("#precisionMetric").textContent =
        `${(metrics.defect_precision * 100).toFixed(1)}%`;
      document.querySelector("#recallMetric").textContent =
        `${(metrics.defect_recall * 100).toFixed(1)}%`;
      document.querySelector("#testCountMetric").textContent =
        `${metrics.sample_count}장`;
      const matrix = metrics.confusion_matrix.rows_actual_columns_predicted;
      document.querySelector("#confusionMatrix").textContent =
        `혼동행렬 (실제 행·예측 열, 정상/불량 순): [[${matrix[0].join(", ")}], [${matrix[1].join(", ")}]]`;
    }
  } catch (error) {
    statusLabel.textContent = error.message || "서버에 연결할 수 없습니다.";
    dot.classList.add("error");
  }
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples", { cache: "no-store" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "시험 샘플을 불러오지 못했습니다.");
    for (const sample of data.samples) {
      const option = document.createElement("option");
      option.value = sample.id;
      option.textContent = sample.name;
      sampleSelect.append(option);
    }
  } catch (error) {
    setMessage(inspectionMessage, error.message || "시험 샘플을 불러오지 못했습니다.", true);
  }
}

function renderResult(result) {
  latestResult = result;
  const resultContent = document.querySelector("#resultContent");
  const badge = document.querySelector("#resultBadge");
  const modelScore = Math.max(0, Math.min(1, result.defect_score));
  document.querySelector("#emptyResult").hidden = true;
  resultContent.hidden = false;
  badge.textContent = result.label_ko;
  badge.className = `result-badge ${result.label}`;
  document.querySelector("#resultDescription").textContent =
    `불량 모델 점수가 판정 임계값 ${result.threshold.toFixed(3)} ` +
    `${result.label === "defect" ? "이상" : "미만"}입니다.`;
  document.querySelector("#scoreValue").textContent = modelScore.toFixed(3);
  document.querySelector("#scoreBar").style.width = `${modelScore * 100}%`;
  document.querySelector("#thresholdValue").textContent =
    `판정 임계값 ${result.threshold.toFixed(3)}`;
  const truthBadge = document.querySelector("#resultSampleTruth");
  if (result.ground_truth === 0 || result.ground_truth === 1) {
    truthBadge.hidden = false;
    truthBadge.textContent =
      `샘플 정답: ${result.ground_truth === 1 ? "불량" : "정상"} · ` +
      (result.ground_truth === Number(result.label === "defect") ? "일치" : "불일치");
  } else {
    truthBadge.hidden = true;
    truthBadge.textContent = "";
  }
  practiceButton.disabled = false;
  geminiButton.disabled = false;
  setMessage(inspectionMessage, "검사를 완료했습니다.");
}

async function runPrediction() {
  predictButton.disabled = true;
  setMessage(inspectionMessage, "모델이 이미지를 분석하고 있습니다.");
  try {
    let response;
    if (selectedSampleId) {
      response = await fetch(
        `/api/samples/${encodeURIComponent(selectedSampleId)}/predict`,
        { method: "POST", cache: "no-store" }
      );
    } else {
      const formData = new FormData();
      formData.append("file", selectedFile);
      response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
        cache: "no-store",
      });
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "이미지 판정에 실패했습니다.");
    renderResult(data);
  } catch (error) {
    setMessage(inspectionMessage, error.message || "이미지 판정에 실패했습니다.", true);
  } finally {
    predictButton.disabled = !(selectedFile || selectedSampleId);
  }
}

function currentReportRequest() {
  if (!latestResult) throw new Error("먼저 이미지를 검사해 주세요.");
  return {
    label: latestResult.label,
    defect_score: latestResult.defect_score,
    threshold: latestResult.threshold,
    model_version: latestResult.model_version,
    product_name: document.querySelector("#productName").value.trim(),
    notes: document.querySelector("#inspectionNotes").value.trim(),
  };
}

async function createPracticeDraft() {
  practiceButton.disabled = true;
  geminiButton.disabled = true;
  setMessage(reportMessage, "연습용 초안을 만들고 있습니다.");
  try {
    const response = await fetch("/api/reports/practice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentReportRequest()),
      cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "연습용 초안을 만들지 못했습니다.");
    draftSource = data.source;
    draftText.value = data.draft;
    document.querySelector("#draftMode").textContent = "연습용 · AI 생성 아님";
    downloadButton.disabled = false;
    setMessage(reportMessage, "연습용 초안을 만들었습니다. 검토 후 수정해 주세요.");
  } catch (error) {
    setMessage(reportMessage, error.message || "연습용 초안을 만들지 못했습니다.", true);
  } finally {
    practiceButton.disabled = !latestResult;
    geminiButton.disabled = !latestResult;
  }
}

async function createGeminiDraft() {
  if (!latestResult) {
    setMessage(reportMessage, "먼저 이미지를 선택하고 판정해 주세요.", true);
    document.querySelector("#imageInput").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  const apiKeyInput = document.querySelector("#geminiKey");
  const apiKey = apiKeyInput.value.trim();
  if (!apiKey) {
    setMessage(reportMessage, "Gemini API 키를 입력하거나 연습용 초안을 사용해 주세요.", true);
    apiKeyInput.focus();
    return;
  }
  const confirmed = window.confirm(
    "검사 결과·제품명·메모만 Google Gemini로 전송합니다. 사진은 보내지 않습니다. " +
    "무료 티어 요청은 Google 제품 개선에 사용될 수 있습니다. 기밀 정보가 없다면 계속할까요?"
  );
  if (!confirmed) return;

  practiceButton.disabled = true;
  geminiButton.disabled = true;
  setMessage(reportMessage, "Google Gemini에 초안을 요청하고 있습니다.");
  try {
    const response = await fetch("/api/reports/gemini", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Gemini-Api-Key": apiKey,
      },
      body: JSON.stringify(currentReportRequest()),
      cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Gemini 요청이 실패했습니다.");
    if (data.source !== "gemini" || typeof data.draft !== "string") {
      throw new Error("Gemini에서 유효한 실제 초안 응답을 받지 못했습니다.");
    }
    draftSource = "gemini";
    draftText.value = data.draft;
    document.querySelector("#draftMode").textContent = "Gemini 실제 생성 · 검토 필요";
    downloadButton.disabled = false;
    setMessage(reportMessage, "실제 Gemini 초안을 받았습니다. 내용을 검토하고 수정해 주세요.");
  } catch (error) {
    setMessage(reportMessage, error.message || "Gemini 요청이 실패했습니다.", true);
  } finally {
    practiceButton.disabled = !latestResult;
    geminiButton.disabled = !latestResult;
  }
}

async function downloadDocx() {
  if (!draftText.value.trim()) {
    setMessage(reportMessage, "다운로드할 초안이 비어 있습니다.", true);
    return;
  }
  downloadButton.disabled = true;
  setMessage(reportMessage, "Word 보고서를 준비하고 있습니다.");
  try {
    const body = {
      ...currentReportRequest(),
      draft: draftText.value,
      source: draftSource,
    };
    const response = await fetch("/api/reports/docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || "Word 파일을 만들지 못했습니다.");
    }
    const file = await response.blob();
    const url = URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = url;
    link.download = "inspection-report.docx";
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setMessage(reportMessage, "Word 보고서를 다운로드했습니다.");
  } catch (error) {
    setMessage(reportMessage, error.message || "Word 파일을 만들지 못했습니다.", true);
  } finally {
    downloadButton.disabled = false;
  }
}

function stopCamera() {
  cameraGeneration += 1;
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
    cameraStream = null;
  }
  cameraVideo.srcObject = null;
  cameraVideo.hidden = true;
  cameraCapture.disabled = true;
  cameraClose.disabled = true;
  cameraOpen.disabled = false;
}

async function waitForCameraFrame(generation) {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    if (generation !== cameraGeneration) return false;
    if (cameraVideo.videoWidth > 0 && cameraVideo.videoHeight > 0) return true;
    await new Promise((resolve) => window.setTimeout(resolve, 100));
  }
  return false;
}

async function openCamera() {
  stopCamera();
  const generation = cameraGeneration;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setMessage(inspectionMessage, "이 브라우저에서는 카메라 기능을 지원하지 않습니다.", true);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    if (generation !== cameraGeneration) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    cameraStream = stream;
    cameraVideo.srcObject = cameraStream;
    cameraVideo.hidden = false;
    cameraCapture.disabled = true;
    cameraClose.disabled = false;
    cameraOpen.disabled = true;
    await cameraVideo.play();
    if (generation !== cameraGeneration) return;
    if (!(await waitForCameraFrame(generation))) {
      if (generation !== cameraGeneration) return;
      throw new Error("카메라 영상 프레임을 받지 못했습니다.");
    }
    if (generation !== cameraGeneration) return;
    cameraCapture.disabled = false;
    setMessage(inspectionMessage, "카메라가 열렸습니다. 촬영 후 스트림은 자동으로 종료됩니다.");
  } catch (error) {
    if (generation !== cameraGeneration) return;
    stopCamera();
    const message = error.name === "NotAllowedError"
      ? "카메라 권한이 거부되었습니다. 브라우저 권한 설정을 확인해 주세요."
      : "카메라를 열 수 없습니다. 다른 앱의 카메라 사용 여부를 확인해 주세요.";
    setMessage(inspectionMessage, message, true);
  }
}

async function capturePhoto() {
  if (!cameraStream || !cameraVideo.videoWidth) {
    setMessage(inspectionMessage, "카메라가 준비될 때까지 기다려 주세요.", true);
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cameraVideo.videoWidth;
  canvas.height = cameraVideo.videoHeight;
  canvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  const generation = cameraGeneration;
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (generation !== cameraGeneration) return;
  stopCamera();
  if (!blob) {
    setMessage(inspectionMessage, "촬영 이미지를 만들지 못했습니다. 다시 시도해 주세요.", true);
    return;
  }
  selectFile(new File([blob], "camera-capture.jpg", { type: "image/jpeg" }));
}

function clearSelectedImage() {
  selectedFile = null;
  selectedSampleId = "";
  imageInput.value = "";
  sampleSelect.value = "";
  previewWrap.hidden = true;
  imagePreview.removeAttribute("src");
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = "";
  }
  updateInputState();
}

imageInput.addEventListener("change", () => selectFile(imageInput.files[0]));
sampleSelect.addEventListener("change", () => {
  const sampleId = sampleSelect.value;
  if (!sampleId) {
    clearSelectedImage();
    return;
  }
  selectedSampleId = sampleId;
  selectedFile = null;
  imageInput.value = "";
  showPreview(
    `/api/samples/${encodeURIComponent(sampleId)}/image`,
    "고정 시험 샘플 원본 이미지"
  );
  updateInputState();
});
predictButton.addEventListener("click", runPrediction);
document.querySelector("#clearImage").addEventListener("click", clearSelectedImage);
cameraOpen.addEventListener("click", openCamera);
cameraCapture.addEventListener("click", capturePhoto);
cameraClose.addEventListener("click", stopCamera);
document.querySelector("#clearKey").addEventListener("click", () => {
  const keyInput = document.querySelector("#geminiKey");
  keyInput.value = "";
  keyInput.focus();
  setMessage(reportMessage, "화면에 입력된 키를 지웠습니다.");
});
practiceButton.addEventListener("click", createPracticeDraft);
geminiButton.addEventListener("click", createGeminiDraft);
downloadButton.addEventListener("click", downloadDocx);
uploadZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadZone.classList.add("dragging");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragging"));
uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadZone.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});
window.addEventListener("beforeunload", stopCamera);

loadStatus();
loadSamples();
