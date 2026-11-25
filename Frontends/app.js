(() => {
  "use strict";

  // ───────── 설정 ─────────
  // 백엔드(Django) 주소. 백엔드 주소가 바뀌면 여기만 고치면 됩니다.
  const API_BASE = "";
  const ENDPOINT = `${API_BASE}/results/`;

  // ───────── 요소 ─────────
  const $ = (id) => document.getElementById(id);
  const el = {
    file: $("file"),
    dropzone: $("dropzone"),
    dzEmpty: $("dz-empty"),
    preview: $("preview"),
    fileName: $("file-name"),
    analyze: $("analyze"),
    analyzeText: $("analyze-text"),
    status: $("status"),
    resultEmpty: $("result-empty"),
    resultBody: $("result-body"),
    imgOrig: $("img-orig"),
    imgHeat: $("img-heat"),
    blend: $("blend"),
    verdict: $("verdict"),
    verdictLabel: $("verdict-label"),
    prob: $("prob"),
    gaugeFill: $("gauge-fill"),
    meta: $("meta"),
    historyList: $("history-list"),
    historyEmpty: $("history-empty"),
    refresh: $("refresh"),
    savePrompt: $("save-prompt"),
    saveYes: $("save-yes"),
    saveNo: $("save-no"),
  };

  let selectedFile = null;
  let previewUrl = null;
  let currentId = null;

  // ───────── 유틸 ─────────
  const absUrl = (u) => (!u ? "" : /^https?:\/\//.test(u) ? u : API_BASE + u);
  const percent = (p) => (p * 100).toFixed(1);
  const isMalignant = (p) => p >= 0.5;
  const fmtTime = (iso) =>
    new Date(iso).toLocaleString("ko-KR", {
      month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit",
    });

  function setStatus(message, type = "") {
    el.status.textContent = message;
    el.status.className = "status" + (type ? " " + type : "");
  }

  function setLoading(on) {
    el.analyze.classList.toggle("loading", on);
    el.analyze.disabled = on || !selectedFile;
    el.analyzeText.textContent = on ? "분석 중…" : "분석하기";
  }

  function connectionMessage(err) {
    if (err instanceof TypeError) {
      return "서버에 연결할 수 없어요.";
    }
    return err.message || "알 수 없는 오류가 발생했어요.";
  }

  // ───────── 파일 선택 ─────────
  function selectFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("이미지 파일만 선택할 수 있어요.", "error");
      return;
    }
    selectedFile = file;

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    el.preview.src = previewUrl;
    el.preview.hidden = false;
    el.dzEmpty.hidden = true;
    el.fileName.textContent = file.name;
    el.analyze.disabled = false;
    setStatus("");
  }

  function resetUpload() {
    selectedFile = null;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;

    el.file.value = "";
    el.preview.removeAttribute("src");
    el.preview.hidden = true;
    el.dzEmpty.hidden = false;
    el.fileName.textContent = "선택된 파일 없음";
    el.analyze.disabled = true;
  }

  el.file.addEventListener("change", () => selectFile(el.file.files[0]));

  ["dragenter", "dragover"].forEach((type) =>
    el.dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    el.dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("drag");
    })
  );
  el.dropzone.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));

  // ───────── 결과 표시 ─────────
  function showResult(data, { askSave = false } = {}) {
    currentId = data.id;
    el.savePrompt.hidden = !askSave;

    const p = data.malignant_prob;
    const malignant = isMalignant(p);

    el.imgOrig.src = absUrl(data.image);
    el.imgHeat.src = absUrl(data.heatmap);
    el.imgHeat.style.opacity = el.blend.value / 100;

    el.verdict.className = "verdict " + (malignant ? "danger" : "safe");
    el.verdictLabel.textContent = malignant ? "악성 가능성이 높아요" : "양성 가능성이 높아요";
    el.prob.textContent = percent(p);
    el.gaugeFill.style.width = "0";
    requestAnimationFrame(() => (el.gaugeFill.style.width = percent(p) + "%"));

    el.meta.textContent = `악성 확률 기준 50% · ${fmtTime(data.created_time)} 분석`;

    el.resultEmpty.hidden = true;
    el.resultBody.hidden = false;

    markActive();
  }

  function resetResult() {
    currentId = null;
    el.savePrompt.hidden = true;
    el.resultBody.hidden = true;
    el.resultEmpty.hidden = false;
  }

  el.blend.addEventListener("input", () => {
    el.imgHeat.style.opacity = el.blend.value / 100;
  });

  // ───────── 분석 요청 ─────────
  async function analyze() {
    if (!selectedFile) return;

    // 저장 여부에 답하지 않고 새로 분석하면 이전 결과는 저장한 것으로 처리
    if (!el.savePrompt.hidden) el.savePrompt.hidden = true;

    setLoading(true);
    setStatus("분석 중입니다… 처음 요청은 조금 더 걸릴 수 있어요.");

    try {
      const body = new FormData();
      body.append("image", selectedFile);

      const res = await fetch(ENDPOINT, { method: "POST", body });
      if (!res.ok) throw new Error(`서버 오류가 발생했어요. (${res.status})`);

      const data = await res.json();
      showResult(data, { askSave: true });
      setStatus("분석이 완료되었어요.", "ok");
      resetUpload();
    } catch (err) {
      setStatus(connectionMessage(err), "error");
    } finally {
      setLoading(false);
    }
  }

  el.analyze.addEventListener("click", analyze);

  // ───────── 기록 ─────────
  let historyData = [];

  async function loadHistory() {
    try {
      const res = await fetch(ENDPOINT);
      if (!res.ok) throw new Error(`기록을 불러오지 못했어요. (${res.status})`);
      const json = await res.json();
      historyData = Array.isArray(json) ? json : json.results || [];
      renderHistory();
    } catch (err) {
      historyData = [];
      renderHistory();
      setStatus(connectionMessage(err), "error");
    }
  }

  function renderHistory() {
    el.historyList.replaceChildren();
    el.historyEmpty.hidden = historyData.length > 0;

    historyData.forEach((item) => {
      const malignant = isMalignant(item.malignant_prob);

      const card = document.createElement("div");
      card.className = "item";
      card.dataset.id = item.id;

      const img = document.createElement("img");
      img.src = absUrl(item.image);
      img.alt = `결과 ${item.id}`;
      img.loading = "lazy";

      const info = document.createElement("div");
      info.className = "info";

      const pill = document.createElement("span");
      pill.className = "pill " + (malignant ? "danger" : "safe");
      pill.textContent = `악성 ${percent(item.malignant_prob)}%`;

      const time = document.createElement("div");
      time.textContent = fmtTime(item.created_time);

      info.append(pill, time);

      const del = document.createElement("button");
      del.className = "del";
      del.type = "button";
      del.title = "삭제";
      del.textContent = "×";
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        removeItem(item.id);
      });

      card.append(img, info, del);
      card.addEventListener("click", () => {
        showResult(item);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });

      el.historyList.append(card);
    });

    markActive();
  }

  function markActive() {
    el.historyList.querySelectorAll(".item").forEach((node) => {
      node.classList.toggle("active", Number(node.dataset.id) === currentId);
    });
  }

  async function removeItem(id) {
    if (!confirm("이 기록을 삭제할까요?")) return;
    try {
      const res = await fetch(`${ENDPOINT}${id}/`, { method: "DELETE" });
      if (!res.ok) throw new Error(`삭제하지 못했어요. (${res.status})`);
      if (currentId === id) resetResult();
      loadHistory();
    } catch (err) {
      setStatus(connectionMessage(err), "error");
    }
  }

  el.refresh.addEventListener("click", loadHistory);

  // ───────── 저장 여부 ─────────
  el.saveYes.addEventListener("click", () => {
    el.savePrompt.hidden = true;
    setStatus("결과가 저장되었어요.", "ok");
    loadHistory();
  });

  el.saveNo.addEventListener("click", async () => {
    if (currentId == null) return;
    el.saveNo.disabled = true;
    try {
      const res = await fetch(`${ENDPOINT}${currentId}/`, { method: "DELETE" });
      if (!res.ok) throw new Error(`삭제하지 못했어요. (${res.status})`);
      resetResult();
      setStatus("저장하지 않고 기록을 삭제했어요.", "ok");
      loadHistory();
    } catch (err) {
      setStatus(connectionMessage(err), "error");
    } finally {
      el.saveNo.disabled = false;
    }
  });

  // ───────── 시작 ─────────
  loadHistory();
})();
