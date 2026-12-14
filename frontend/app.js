const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(element => [element.id, element]));
const browserKey = "smartcare.browserId";
const manualOnly = new URLSearchParams(window.location.search).get("manual_only") === "1";
const browserId = localStorage.getItem(browserKey) || crypto.randomUUID();
localStorage.setItem(browserKey, browserId);
const categories = {washer: "세탁기", air_conditioner: "에어컨", dryer: "건조기", other: "기타 가전"};
const washerTypeChoices = {front_loader: "LG 드럼 세탁기", top_loader: "LG 통돌이 세탁기",
  wash_tower: "LG 워시타워", mini_washer: "LG 미니세탁기", unknown: "유형도 확인 어려움"};
const washerTypes = {...washerTypeChoices, wash_combo: "LG 워시콤보"};
const deviceKey = "smartcare.devices";
const devices = JSON.parse(localStorage.getItem(deviceKey) || "[]");
const legacyModel = localStorage.getItem("smartcare.washerModel");
if (legacyModel && !localStorage.getItem(deviceKey)) {
  devices.push({id: crypto.randomUUID(), category: "washer", model: legacyModel, name: legacyModel});
  localStorage.setItem(deviceKey, JSON.stringify(devices));
}
let supportedModels = [];
let currentCase = null;
let selectedFiles = [];
let busy = false;
let capture = null;
let editingReport = false;
let reportMediaKey = "";
let modelCamera = null;
const reportMediaUrls = [];
const maxMediaBytes = 25 * 1024 * 1024;

async function api(path, options) {
  const headers = new Headers(options?.headers);
  headers.set("X-SmartCare-Browser", browserId);
  const response = await fetch(path, {...options, headers});
  const data = await response.json();
  if (path === "/api/model-photo" && response.status === 404) throw new Error("사진 인식 기능을 적용하려면 서버를 다시 시작해 주세요.");
  if (!response.ok) throw new Error(data.error || "요청을 처리하지 못했어요.");
  return data;
}

function post(path, payload) {
  return api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
}

// Keep forms and results in the same scrollable conversation as messages.
for (const id of ["saved-report", "evidence-panel", "schedule-panel", "schedule-complete", "customer-report", "choices", "chat-form"]) {
  ui.messages.append(ui[id]);
}

function show(panel) {
  if (panel !== "chat") closeCapture();
  if (panel !== "device") closeModelCamera();
  if (panel === "chat") {
    ui.messages.insertBefore(ui["customer-report"], ui.choices);
    renderCustomerReport(currentCase?.customer_report);
  }
  for (const name of ["device", "chat", "history", "reports", "videos"]) {
    ui[name + "-panel"].hidden = name !== panel;
    if (name === panel) ui[name + "-tab"].setAttribute("aria-current", "page");
    else ui[name + "-tab"].removeAttribute("aria-current");
  }
}

const guidePhotos = {
  "washer-model-label": "LG 통돌이 세탁기에서 모델명이 표시되는 라벨 위치입니다. 라벨의 위치와 모양은 제품마다 달라요.",
  "washer-error-display": "세탁기 조작부의 디지털 표시창에 OE가 표시된 예시입니다. 표시창의 위치는 모델에 따라 다를 수 있어요.",
  "washer-error-display-front": "드럼 세탁기 표시창에 OE가 표시된 예시입니다. 표시창 위치는 모델마다 다를 수 있어요.",
  "washer-error-display-tower": "워시타워의 세탁기 조작부에 OE가 표시된 예시입니다. 표시창 위치는 모델마다 다를 수 있어요.",
  "washer-error-display-mini": "미니세탁기 조작부에 OE가 표시된 예시입니다. 표시창 위치는 모델마다 다를 수 있어요.",
  "washer-error-display-combo": "워시콤보 조작부에 OE가 표시된 예시입니다. 표시창 위치는 모델마다 다를 수 있어요.",
  "drain-hose-down": "세탁기 뒤 배수 호스를 바닥 쪽으로 내린 모습입니다.",
  "drain-hose-straight": "배수 호스가 눌리거나 꺾이지 않게 완만하게 놓인 모습입니다.",
  "balance-laundry": "세탁물이 한쪽에 몰리지 않도록 세탁통에 고르게 편 모습입니다.",
  "washer-door": "세탁기 문이 테두리에 맞춰 완전히 닫힌 모습입니다.",
  "inlet-tap": "세탁기 급수 호스가 연결된 벽면 수도꼭지의 위치를 보여주는 사진입니다.",
};
const actionPhotos = {
  "inlet-hose": "세탁기 뒤쪽 급수구에서 벽면으로 이어지는 급수 호스",
  "washer-load": "멈춘 세탁기에서 두꺼운 빨랫감을 한 장 덜어내는 모습",
  "washer-controls": "세탁기 조작부에 있는 버튼과 잠금 표시의 예시",
  "washer-clean-tub": "통세척 전에 내용물을 비운 세탁통",
  "washer-frozen-hose": "배수 호스의 언 부분을 수건으로 감싼 모습",
  "washer-stopped": "세탁기 문을 닫고 작동을 멈춘 상태",
  "washer-clear-space": "세탁기에 닿을 수 있는 빨래 바구니를 옆으로 옮기는 모습",
};

const supportVideos = {
  "1780183": ["3U-kcy6yRzE", "드럼세탁기 OE 배수 문제"],
  "1779828": ["9EcZldsvb1w", "세탁기 IE 급수 문제"],
  "20150465968160": ["4uuUEdBmx-I", "세탁기 탈수 소음"],
  "20153937067714": ["pNtLfIHhxok", "트롬 세탁기 UE 탈수 문제"],
};

function supportVideoPlayer(videoId, title, provider = "youtube") {
  const guide = document.createElement("figure");
  guide.className = "guide-video";
  const label = document.createElement("figcaption");
  label.textContent = "LG전자 동영상 안내 · " + title;
  const player = document.createElement("iframe");
  player.title = title;
  player.referrerPolicy = "strict-origin-when-cross-origin";
  player.allow = "autoplay; encrypted-media; picture-in-picture; fullscreen";
  player.loading = "lazy";
  const vimeo = provider === "vimeo";
  player.src = (vimeo ? "https://player.vimeo.com/video/" : "https://www.youtube-nocookie.com/embed/") +
    encodeURIComponent(videoId) + (vimeo ? "?autoplay=1&muted=1" : "?autoplay=1&mute=1&playsinline=1");
  const link = document.createElement("a");
  link.href = (vimeo ? "https://vimeo.com/" : "https://www.youtube.com/watch?v=") + encodeURIComponent(videoId);
  link.textContent = vimeo ? "Vimeo에서 열기" : "YouTube에서 열기";
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  guide.append(label, player, link);
  return guide;
}

let videoCatalog;
function loadVideoCatalog() {
  videoCatalog ??= api("/support-videos.json").catch(error => {
    videoCatalog = null;
    throw error;
  });
  return videoCatalog;
}

async function showVideoCatalog() {
  show("videos");
  const filter = document.getElementById("video-search");
  const list = document.getElementById("video-list");
  const count = document.getElementById("video-count");
  count.textContent = "영상 목록을 불러오는 중이에요.";
  try {
    const articles = await loadVideoCatalog();
    const total = new Set(articles.flatMap(article => article.videos.map(video => video.provider + ":" + video.id))).size;
    function render() {
      const terms = filter.value.trim().toLowerCase().split(/\s+/);
      const matches = articles.filter(article => {
        const text = [article.title, article.symptom, ...article.products, ...article.videos.map(video => video.title)].join(" ").toLowerCase();
        return terms.every(term => text.includes(term));
      });
      count.textContent = `수집 범위 · 도움말 ${articles.length}개, 중복 제외 영상 ${total}개 · 검색 결과 ${matches.length}개`;
      list.replaceChildren(...matches.map(article => {
        const item = document.createElement("li");
        const details = document.createElement("details");
        const title = document.createElement("summary");
        title.textContent = article.title;
        const description = document.createElement("p");
        description.className = "hint";
        description.textContent = [...article.products, article.symptom].filter(Boolean).join(" · ");
        const source = document.createElement("a");
        source.href = "https://www.lge.co.kr/support/" + article.id;
        source.target = "_blank";
        source.rel = "noopener noreferrer";
        source.textContent = "LG전자 공식 도움말";
        details.append(title, description, source);
        details.addEventListener("toggle", () => {
          if (details.open) details.append(...article.videos.map(video => supportVideoPlayer(video.id, video.title, video.provider)));
          else details.querySelectorAll(".guide-video").forEach(player => player.remove());
        });
        item.append(details);
        return item;
      }));
    }
    filter.oninput = render;
    render();
  } catch {
    count.textContent = "영상 목록을 불러오지 못했어요. 메뉴에서 다시 열어 주세요.";
  }
}

function appendMessage(text, customer = false, illustration) {
  const message = document.createElement("div");
  let hasVideo = Promise.resolve(false);
  message.className = customer ? "message customer" : "message";
  if (customer) {
    message.textContent = text;
  } else {
    // Earlier consultations may contain the PDF citation in saved messages.
    text = text.replace(/^출처: [^\n]*, PDF \d+쪽\s*\n/gm, "");
    const videos = new Set();
    const articleIds = new Set();
    const bold = /^(?:[A-Za-z0-9]{2,4} · |자가조치 \d+단계|직전 안내|LG전자 공식 도움말을 바탕으로 확인할게요|매뉴얼에 따라 먼저 확인할게요|이 조치를 해보셨나요|[‘']네[’'])|(?:중 하나로 알려주세요|로 알려주세요)\.$/;
    for (const line of text.split("\n").filter(line => line.trim())) {
      const paragraph = document.createElement("p");
      paragraph.className = line.startsWith("출처:") ? "reply-source" : "reply-paragraph";
      const contents = bold.test(line) ? document.createElement("strong") : paragraph;
      const parts = line.split(/(https:\/\/www\.lge\.co\.kr\/support\/solutions-\d+)/g);
      parts.forEach((part, index) => {
        if (index % 2 === 0) {
          contents.append(part);
          return;
        }
        const link = document.createElement("a");
        link.href = part;
        link.textContent = "LG전자 공식 도움말";
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        contents.append(link);
        const video = supportVideos[part.split("-").at(-1)];
        if (video) videos.add(video);
        else articleIds.add(part.split("/").at(-1));
      });
      if (contents !== paragraph) paragraph.append(contents);
      message.append(paragraph);
    }
    for (const video of videos) message.append(supportVideoPlayer(...video));
    hasVideo = articleIds.size ? loadVideoCatalog().then(articles => {
      const displayed = new Set([...videos].map(([id]) => "youtube:" + id));
      for (const article of articles) {
        if (!articleIds.has(article.id)) continue;
        for (const video of article.videos) {
          const key = video.provider + ":" + video.id;
          if (displayed.has(key)) continue;
          displayed.add(key);
          message.append(supportVideoPlayer(video.id, video.title, video.provider));
        }
      }
      return displayed.size > 0;
    }).catch(() => videos.size > 0) : Promise.resolve(videos.size > 0);
  }
  const jpeg = Object.hasOwn(actionPhotos, illustration);
  if (!customer && (jpeg || Object.hasOwn(guidePhotos, illustration))) {
    const figure = document.createElement("figure");
    figure.className = "guide-photo";
    const photo = document.createElement("img");
    const officialLabel = illustration === "washer-model-label";
    photo.src = officialLabel ? "/guides/washer-model-label-official.jpg" : "/guides/" + illustration + (jpeg ? ".jpg" : ".png");
    photo.alt = jpeg ? actionPhotos[illustration] : guidePhotos[illustration];
    const caption = document.createElement("figcaption");
    caption.textContent = (officialLabel ? "" : "AI 생성 예시 · 모델별 위치가 다를 수 있어요. ") + photo.alt;
    if (officialLabel) {
      const source = document.createElement("a");
      source.href = "https://www.lge.co.kr/support/solutions-1006687";
      source.target = "_blank";
      source.rel = "noopener noreferrer";
      source.textContent = "LG전자 공식 모델명 확인 안내";
      caption.append(" ", source);
    }
    photo.onerror = () => figure.remove();
    figure.append(photo, caption);
    if (officialLabel || illustration.startsWith("washer-error-display")) message.append(figure);
    else hasVideo.then(visible => { if (!visible) message.append(figure); });
  }
  ui.transcript.append(message);
  return message;
}

function showReply(data) {
  currentCase = data;
  renderSavedReport(data);
  renderCustomerReport(data.customer_report);
  const history = data.related_count ? " · 같은 기기 이전 상담 " + data.related_count + "건" : "";
  ui["current-model"].textContent = [categories[data.category], data.device_name, data.model || washerTypes[data.washer_type]]
    .filter((value, index, values) => value && values.indexOf(value) === index).join(" · ") + history;
  if (data.model_picker && supportedModels.length) {
    ui["current-model"].textContent = "매뉴얼이 연결된 세탁기 모델 " + supportedModels.length + "개";
  }
  const reply = data.message ? appendMessage(data.message, false, data.illustration) : ui.transcript.lastElementChild;
  const choices = Array.isArray(data.choices) ? data.choices : [];
  const expectsReply = ["collecting", "checking_condition", "awaiting_action_result", "service_offered", "sound_consult"].includes(data.status);
  // A server started before a frontend update may still use the older response format.
  const modelPicker = data.model_picker === true;
  // 에러코드·모델명을 묻는 단계(collecting)는 버튼에 없는 코드도 바로 쓸 수 있게 입력창을 함께 보여준다.
  const freeText = data.status === "collecting";
  ui["chat-form"].hidden = !modelPicker && (!expectsReply || (choices.length > 0 && !freeText));
  ui["chat-input"].placeholder = modelPicker ? "모델명으로 검색하거나 제품 라벨의 모델명을 입력해 주세요"
    : freeText && choices.length ? "버튼에 없는 코드는 여기에 입력해 주세요 (예: dE4)" : "답변을 입력해 주세요";
  if (modelPicker) ui["chat-input"].setAttribute("list", "supported-models");
  else ui["chat-input"].removeAttribute("list");
  ui.choices.replaceChildren();
  ui.choices.hidden = choices.length === 0;
  if (choices.length) {
    const options = modelPicker || freeText || data.status === "choosing_washer_type" ? choices : [...choices, "직접 입력"];
    for (const choice of options) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "choice-bubble";
      button.textContent = choice;
      button.onclick = () => {
        if (busy) return;
        if (choice === "직접 입력") {
          ui["chat-form"].hidden = false;
          ui["chat-input"].focus();
        } else sendMessage(choice);
      };
      ui.choices.append(button);
    }
  }

  const collectingReport = editingReport || data.status === "collecting_report";
  const collectingMedia = !editingReport && data.status === "collecting_attachments";
  ui["evidence-panel"].hidden = !(collectingReport || collectingMedia);
  if (collectingReport || collectingMedia) {
    ui["report-fields"].hidden = collectingMedia;
    ui["detail-fields"].hidden = collectingMedia;
    ui.detail.required = !collectingMedia;
    updateCustomFields();
    ui["attachment-fields"].hidden = !data.can_attach;
    ui["evidence-title"].textContent = editingReport ? "증상 기록 수정" : collectingReport ? "어떤 문제가 있었나요?" : "증상 사진·영상·녹음";
    ui["evidence-description"].textContent = collectingReport
      ? (data.can_attach ? "증상이 나타난 상황을 적고, 참고할 사진·동영상·녹음이 있으면 함께 첨부해 주세요."
        : "증상이 나타난 상황을 적어 주세요.")
      : "증상을 보여주는 자료를 첨부하거나 바로 촬영·녹음하세요.";
    ui["evidence-submit"].textContent = editingReport ? "수정 사항 저장" : collectingReport ? "증상 기록 저장" : "다음";
    (collectingMedia ? ui.files : ui.detail).focus();
  }
  ui["cancel-report-edit"].hidden = !editingReport;
  ui["schedule-panel"].hidden = editingReport || data.status !== "service_requested";
  ui["schedule-complete"].hidden = editingReport || !data.schedule;
  if (!editingReport && data.status === "service_requested") ui["visit-date"].focus();
  if (!editingReport && data.schedule) {
    ui["scheduled-time"].textContent = scheduleTime.format(new Date(data.schedule.preferred_visit_at));
    ui["completion-title"].focus({preventScroll: true});
  }
  requestAnimationFrame(() => {
    const active = ["evidence-panel", "schedule-panel", "schedule-complete", "customer-report", "saved-report"]
      .map(id => ui[id]).find(element => !element.hidden);
    if (!editingReport && data.schedule) ui["schedule-complete"].scrollIntoView({block: "start"});
    else if (reply) reply.scrollIntoView({block: "nearest"});
    else if (active) active.scrollIntoView({block: "nearest"});
  });
}

function renderCustomerReport(report) {
  // 상담이 끝나면 리포트 두 개를 따로 연다: 고객 리포트(쉬운 말, backend/customer_page.py), 기사 리포트(/tech/, 이 PC에서만).
  const list = ui["customer-report-values"];
  list.replaceChildren();
  ui["customer-report"].hidden = !report;
  if (!report) return;
  const customer = reportButton("고객 리포트", "나를 위한 쉬운 안내", () => openCustomerReport(report.case_id));
  list.append(customer);
  if (report.status === "service_submitted" && ["127.0.0.1", "localhost"].includes(location.hostname)) {
    const tech = reportButton("기사 리포트", "방문 기사님이 보는 점검 자료 (이 PC에서만)");
    tech.href = "/tech/" + encodeURIComponent(report.case_id);
    tech.target = "_blank";
    tech.rel = "noopener";
    list.append(tech);
  }
}

function reportButton(title, hint, onClick) {
  const link = document.createElement("a");
  link.className = "report-button";
  link.href = "#";
  const name = document.createElement("strong");
  name.textContent = title;
  const small = document.createElement("small");
  small.textContent = hint;
  link.append(name, small);
  if (onClick) link.onclick = event => { event.preventDefault(); onClick(); };
  return link;
}

async function openCustomerReport(caseId) {
  // 고객 리포트는 이 브라우저의 상담에만 열리므로(X-SmartCare-Browser), 받아서 새 탭에 보여 준다.
  const tab = window.open("", "_blank");
  try {
    const response = await fetch("/api/cases/" + encodeURIComponent(caseId) + "/customer-page",
      {headers: {"X-SmartCare-Browser": browserId}});
    if (!response.ok) throw new Error("리포트를 불러오지 못했습니다.");
    const url = URL.createObjectURL(new Blob([await response.text()], {type: "text/html"}));
    if (tab) tab.location = url; else window.open(url, "_blank");
  } catch (error) {
    if (tab) tab.close();
    ui["chat-status"].textContent = error.message;
  }
}

const reportLabels = {purchase_period: "제품 구매 시기", symptom_category: "증상 유형", cycle_stage: "작동 단계",
  first_observed: "처음 발생한 시점", frequency: "발생 빈도", prior_actions: "이미 해본 조치와 결과"};

function renderSavedReport(data) {
  ui["saved-report"].hidden = !data.detail;
  ui["edit-report"].hidden = editingReport;
  ui["saved-report-values"].replaceChildren();
  renderReportMedia(data);
  if (!data.detail) return;
  const fields = data.report_fields || {};
  for (const [label, value] of [["상세 증상", data.detail], ...Object.entries(reportLabels).map(([key, name]) => [name, fields[key]])]) {
    if (!value) continue;
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    ui["saved-report-values"].append(term, description);
  }
}

function clearReportMedia() {
  reportMediaKey = "";
  for (const url of reportMediaUrls.splice(0)) URL.revokeObjectURL(url);
  ui["saved-report-media"].replaceChildren();
  ui["saved-report-media"].hidden = true;
}

function renderReportMedia(data) {
  const attachments = data.media || [];
  const key = attachments.length ? [data.case_id, ...attachments.map(item => item.id)].join("/") : "";
  if (key === reportMediaKey) return;
  clearReportMedia();
  if (!key) return;
  reportMediaKey = key;
  const gallery = ui["saved-report-media"];
  gallery.hidden = false;
  for (const item of attachments) {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = item.name;
    figure.append(caption);
    gallery.append(figure);
    fetch("/api/cases/" + data.case_id + "/media/" + item.id, {headers: {"X-SmartCare-Browser": browserId}})
      .then(response => {
        if (!response.ok) throw new Error();
        return response.blob();
      })
      .then(blob => {
        if (!figure.isConnected) return;
        const url = URL.createObjectURL(blob);
        reportMediaUrls.push(url);
        const kind = item.mime.split("/")[0];
        const preview = document.createElement(kind === "image" ? "img" : kind);
        if (kind === "image") preview.alt = "저장한 증상 사진 " + item.name;
        else { preview.controls = true; preview.preload = "metadata"; }
        preview.src = url;
        figure.prepend(preview);
      })
      .catch(() => {
        if (figure.isConnected) caption.textContent = item.name + " · 파일을 불러오지 못했어요.";
      });
  }
}

ui["edit-report"].onclick = () => {
  if (busy || !currentCase?.detail) return;
  closeCapture();
  editingReport = true;
  ui["report-save-status"].textContent = "";
  fillReportForm(currentCase);
  showReply({...currentCase, message: null});
  ui.choices.hidden = true;
  ui["chat-form"].hidden = true;
};

ui["cancel-report-edit"].onclick = () => {
  editingReport = false;
  showReply({...currentCase, message: null});
  ui["edit-report"].focus();
};

async function run(task) {
  if (busy) return;
  busy = true;
  const buttons = ["new-chat", "chat-form", "evidence-submit", "schedule-submit"].map(id =>
    ui[id].matches("button") ? ui[id] : ui[id].querySelector("button"));
  buttons.forEach(button => { button.disabled = true; });
  ui["chat-status"].textContent = "";
  try {
    await task();
  } catch (error) {
    ui["chat-status"].textContent = error.message;
  } finally {
    busy = false;
    buttons.forEach(button => { button.disabled = false; });
  }
}

function clearFiles() {
  for (const entry of selectedFiles) URL.revokeObjectURL(entry.url);
  selectedFiles = [];
  renderFiles();
}

function startChat(force = false) {
  show("chat");
  if (currentCase && !force) return;
  if (busy) return;
  currentCase = null;
  resetChat();
  appendMessage("어떤 제품에 문제가 있나요?");
  setStartChoices(Object.entries(categories).map(([category, label]) => [label, () => chooseDevice(category)]));
}

function startSoundChat(alertId) {
  // 새로 고침해도 같은 알림으로 상담이 또 만들어지지 않게 주소에서 알림 ID를 지운다.
  const url = new URL(window.location.href);
  url.searchParams.delete("sound");
  history.replaceState(null, "", url.pathname + url.search);
  show("chat");
  currentCase = null;
  resetChat();
  return run(async () => {
    const data = await post("/api/cases/sound", {sound: alertId});
    const notice = appendMessage("LG ThinQ 소리 알림");
    notice.classList.add("sound-notice");
    showReply(data);
    if (data.sound_clip) {
      const player = document.createElement("audio");
      player.controls = true;
      player.preload = "none";
      player.src = data.sound_clip;
      const label = document.createElement("small");
      label.textContent = "감지된 소리 다시 듣기";
      ui.transcript.lastElementChild.append(label, player);
    }
  }).then(() => {
    if (currentCase) return;
    const error = ui["chat-status"].textContent;
    startChat(true);
    ui["chat-status"].textContent = error;
  });
}

function resetChat() {
  closeCapture();
  editingReport = false;
  ui["saved-report"].hidden = true;
  renderCustomerReport(null);
  clearReportMedia();
  ui["report-save-status"].textContent = "";
  ui.transcript.replaceChildren();
  ui.choices.replaceChildren();
  ui.choices.hidden = true;
  ui["chat-form"].hidden = true;
  ui["current-model"].textContent = "";
  ui["chat-status"].textContent = "";
  ui["chat-input"].value = "";
  ui["evidence-form"].reset();
  updateCustomFields();
  clearFiles();
  ui["evidence-panel"].hidden = true;
  ui["evidence-form"].hidden = false;
  ui["schedule-form"].reset();
  ui["schedule-panel"].hidden = true;
  ui["schedule-complete"].hidden = true;
}

function setStartChoices(entries) {
  ui.choices.replaceChildren();
  ui.choices.hidden = false;
  for (const [label, action] of entries) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "choice-bubble";
    button.textContent = label;
    button.onclick = action;
    ui.choices.append(button);
  }
}

function chooseDevice(category) {
  if (busy) return;
  appendMessage(categories[category], true);
  const available = devices.filter(device => device.category === category);
  if (available.length === 0) return createCase(category);
  appendMessage("상담할 기기를 선택해 주세요.");
  setStartChoices([
    ...available.map(device => [deviceLabel(device), () => createCase(category, device)]),
    ["등록하지 않은 기기", () => createCase(category)],
  ]);
}

function createCase(category, device) {
  return run(async () => {
    const data = await post("/api/cases", {category, model: device?.model || null,
      device_id: device?.id || null, device_name: device?.name || null,
      washer_type: device?.washer_type || null,
      guidance_mode: manualOnly ? "manual_only" : "hybrid"});
    if (device) appendMessage(deviceLabel(device), true);
    showReply(data);
  });
}

function deviceLabel(device) {
  const model = device.model || washerTypes[device.washer_type] || "모델 미확인";
  return device.name === model ? model : device.name + " · " + model;
}

ui["device-tab"].onclick = () => show("device");
ui["chat-tab"].onclick = () => startChat();
ui["device-start"].onclick = () => startChat(true);
ui["new-chat"].onclick = () => startChat(true);
for (const [key, label] of Object.entries(categories)) {
  ui["device-category"].add(new Option(label, key));
}
ui["device-washer-type"].add(new Option("세탁기 유형을 선택해 주세요", ""));
for (const [key, label] of Object.entries(washerTypeChoices)) {
  ui["device-washer-type"].add(new Option(label, key));
}

function updateDeviceModelFields() {
  const washer = ui["device-category"].value === "washer";
  const unknown = washer && ui["device-model-unknown"].checked;
  ui["model-unknown-label"].hidden = !washer;
  ui["device-model-field"].hidden = unknown;
  ui["model-input"].disabled = unknown;
  ui["model-input"].required = !unknown;
  ui["device-washer-type-field"].hidden = !unknown;
  ui["device-washer-type"].disabled = !unknown;
  ui["device-washer-type"].required = unknown;
  ui["model-toggle"].hidden = !washer || unknown;
  closeModelOptions();
}
ui["device-category"].onchange = updateDeviceModelFields;
ui["device-model-unknown"].onchange = updateDeviceModelFields;
updateDeviceModelFields();
function closeModelOptions() {
  ui["model-options"].hidden = true;
  ui["model-input"].setAttribute("aria-expanded", "false");
  ui["model-toggle"].setAttribute("aria-expanded", "false");
}
function showModelOptions(filter = "") {
  const matches = supportedModels.filter(model => model.toUpperCase().includes(filter.trim().toUpperCase()));
  ui["model-options"].replaceChildren();
  if (!matches.length) { closeModelOptions(); return; }
  for (const model of matches) {
    const option = document.createElement("button");
    option.type = "button";
    option.setAttribute("role", "option");
    option.textContent = model;
    option.onclick = () => { ui["model-input"].value = model; closeModelOptions(); ui["model-input"].focus(); };
    ui["model-options"].append(option);
  }
  ui["model-options"].hidden = false;
  ui["model-input"].setAttribute("aria-expanded", "true");
  ui["model-toggle"].setAttribute("aria-expanded", "true");
}
ui["model-toggle"].onclick = () => {
  if (ui["model-options"].hidden) showModelOptions(); else closeModelOptions();
};
ui["model-input"].addEventListener("input", () => {
  if (ui["device-category"].value === "washer") showModelOptions(ui["model-input"].value);
});
ui["model-input"].addEventListener("keydown", event => { if (event.key === "Escape") closeModelOptions(); });
document.addEventListener("click", event => { if (!event.target.closest(".model-picker")) closeModelOptions(); });
ui["model-photo"].addEventListener("click", () => { ui["model-photo"].value = ""; });
ui["model-photo"].onchange = async () => {
  const file = ui["model-photo"].files[0];
  if (!file) return;
  closeModelCamera();
  await identifyModelPhoto(file);
};
function closeModelCamera() {
  const session = modelCamera;
  modelCamera = null;
  session?.stream?.getTracks().forEach(track => track.stop());
  ui["model-camera-preview"].srcObject = null;
  ui["model-camera"].hidden = true;
}
ui["model-camera-open"].onclick = async () => {
  closeModelCamera();
  if (!navigator.mediaDevices?.getUserMedia) {
    ui["model-photo-status"].textContent = "이 환경에서는 카메라를 열 수 없어요. 사진에서 선택해 주세요.";
    return;
  }
  const session = {};
  modelCamera = session;
  ui["model-photo-status"].textContent = "카메라 사용 권한을 확인해 주세요.";
  try {
    session.stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: "environment"}}, audio: false});
    if (modelCamera !== session) { session.stream.getTracks().forEach(track => track.stop()); return; }
    ui["model-camera-preview"].srcObject = session.stream;
    ui["model-camera"].hidden = false;
    await ui["model-camera-preview"].play();
    ui["model-photo-status"].textContent = "라벨의 모델명이 잘 보이도록 맞춘 뒤 사진을 찍어 주세요.";
  } catch (error) {
    if (modelCamera !== session) return;
    closeModelCamera();
    ui["model-photo-status"].textContent = error.name === "NotAllowedError" ? "카메라 권한이 허용되지 않았어요. 브라우저 권한을 확인하거나 사진에서 선택해 주세요." : "카메라를 열지 못했어요. 연결을 확인하거나 사진에서 선택해 주세요.";
  }
};
ui["model-camera-cancel"].onclick = () => { closeModelCamera(); ui["model-photo-status"].textContent = "촬영을 취소했어요."; };
ui["model-camera-take"].onclick = () => {
  const video = ui["model-camera-preview"];
  if (!video.videoWidth || !video.videoHeight) { ui["model-photo-status"].textContent = "카메라가 준비되면 다시 촬영해 주세요."; return; }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  closeModelCamera();
  canvas.toBlob(blob => {
    if (!blob) { ui["model-photo-status"].textContent = "사진을 저장하지 못했어요. 다시 촬영해 주세요."; return; }
    identifyModelPhoto(new File([blob], "model-label.jpg", {type: "image/jpeg"}));
  }, "image/jpeg", .85);
};
async function identifyModelPhoto(file) {
  ui["model-photo-name"].textContent = "선택한 사진: " + file.name;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 5 * 1024 * 1024) {
    ui["model-photo-status"].textContent = "5MB 이하의 JPG, PNG 또는 WebP 사진을 선택해 주세요.";
    return;
  }
  ui["model-photo"].disabled = true;
  ui["model-camera-open"].disabled = true;
  ui["model-photo-status"].textContent = "사진에서 모델명을 확인하고 있어요.";
  try {
    const result = await api("/api/model-photo", {method: "POST", headers: {"Content-Type": file.type}, body: file});
    if (result.model) {
      ui["model-input"].value = result.model;
      closeModelOptions();
      ui["model-photo-status"].textContent = "사진에서 " + result.model + "을 읽었어요. 저장하기 전에 제품 라벨과 일치하는지 확인해 주세요.";
    } else {
      ui["model-photo-status"].textContent = "모델명을 읽지 못했어요. 제품 전체 사진이라면 모델명이 적힌 라벨을 가까이서 다시 찍어 주세요. 직접 입력하거나 목록에서 선택할 수도 있어요.";
    }
  } catch (error) { ui["model-photo-status"].textContent = "사진 확인에 실패했어요. " + error.message; }
  finally { ui["model-photo"].disabled = false; ui["model-camera-open"].disabled = false; }
}

function renderDevices() {
  ui["device-list"].replaceChildren();
  ui["device-list-empty"].hidden = devices.length > 0;
  for (const device of devices) {
    const item = document.createElement("li");
    const category = document.createElement("span");
    category.className = "device-category-badge";
    category.textContent = categories[device.category] || "기타 가전";
    const details = document.createElement("div");
    details.className = "device-details";
    const title = document.createElement("strong");
    const model = device.model || washerTypes[device.washer_type] || "모델 미확인";
    title.textContent = device.name && device.name !== model ? device.name : model;
    details.append(title);
    if (device.name && device.name !== model) {
      const modelLabel = document.createElement("span");
      modelLabel.textContent = "모델명 · " + model;
      details.append(modelLabel);
    }
    item.append(category, details);
    ui["device-list"].append(item);
  }
}

ui["device-form"].onsubmit = event => {
  event.preventDefault();
  const type = ui["device-washer-type"].disabled ? null : ui["device-washer-type"].value;
  const value = type ? null : ui["model-input"].value.trim().toUpperCase();
  if (!type && !/^[A-Z0-9.-]{2,40}$/.test(value)) {
    ui["device-status"].textContent = "제품 라벨의 모델명을 확인해 주세요.";
    return;
  }
  const category = ui["device-category"].value;
  const name = ui["device-name"].value.trim() || value || washerTypes[type];
  if (devices.some(device => device.category === category && device.model === value && device.washer_type === (type || undefined) && device.name === name)) {
    ui["device-status"].textContent = "이미 등록한 기기입니다. 같은 모델이 여러 대라면 별명을 다르게 입력해 주세요.";
    return;
  }
  try {
    const device = {id: crypto.randomUUID(), category, model: value, name, ...(type ? {washer_type: type} : {})};
    localStorage.setItem(deviceKey, JSON.stringify([...devices, device]));
    devices.push(device);
  } catch {
    ui["device-status"].textContent = "브라우저에서 모델명을 저장할 수 없어요.";
    return;
  }
  ui["model-input"].value = "";
  closeModelOptions();
  ui["model-photo-status"].textContent = "";
  ui["model-photo-name"].textContent = "선택한 사진이 없어요.";
  ui["model-photo"].value = "";
  ui["device-name"].value = "";
  renderDevices();
  ui["device-status"].textContent = type ? washerTypes[type] + " 유형으로 저장했어요." : category === "washer" && supportedModels.includes(value)
    ? value + " 모델을 저장했어요."
    : value + " 모델을 저장했어요. 등록된 자가조치 매뉴얼이 없으면 A/S를 안내합니다.";
};

const statusNames = {collecting: "상담 중", choosing_washer_type: "제품 유형 확인 중", checking_condition: "점검 중", awaiting_action_result: "조치 결과 확인 중",
  resolved: "해결됨", collecting_report: "증상 기록 중", collecting_attachments: "증상 자료 첨부 중", service_offered: "A/S 의사 확인 중",
  service_requested: "방문 일정 입력 전", service_submitted: "A/S 신청 저장", service_declined: "상담 종료",
  sound_consult: "소리 알림 상담 중"};
const formatTime = new Intl.DateTimeFormat("ko-KR", {dateStyle: "medium", timeStyle: "short"});
const scheduleTime = new Intl.DateTimeFormat("ko-KR", {dateStyle: "long", timeStyle: "short", timeZone: "Asia/Seoul"});
const todayParts = new Intl.DateTimeFormat("en", {year: "numeric", month: "2-digit", day: "2-digit", timeZone: "Asia/Seoul"})
  .formatToParts(new Date());
const today = Object.fromEntries(todayParts.map(part => [part.type, part.value]));
ui["visit-date"].min = [today.year, today.month, today.day].join("-");

ui["schedule-form"].onsubmit = event => {
  event.preventDefault();
  if (currentCase?.status !== "service_requested") return;
  return run(async () => {
    const data = await post("/api/cases/" + currentCase.case_id + "/schedule", {
      date: ui["visit-date"].value, time: ui["visit-time"].value, phone: ui["callback-phone"].value.trim(),
    });
    ui["schedule-form"].reset();
    showReply(data);
  });
};

ui["history-tab"].onclick = async () => {
  show("history");
  ui["history-list"].replaceChildren();
  ui["history-status"].textContent = "상담 이력을 불러오는 중입니다.";
  try {
    const {cases} = await api("/api/cases");
    ui["history-status"].textContent = cases.length ? "" : "아직 저장된 상담이 없습니다.";
    for (const item of cases) {
      const row = document.createElement("li");
      const info = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = [categories[item.category], item.device_name, item.model || washerTypes[item.washer_type], item.display_label || item.error_code]
        .filter((value, index, values) => value && values.indexOf(value) === index).join(" · ");
      const dates = document.createElement("p");
      dates.className = "hint";
      dates.textContent = formatTime.format(new Date(item.created_at)) + " 시작 · " +
        formatTime.format(new Date(item.updated_at || item.created_at)) + " 최근 기록 · " +
        (statusNames[item.status] || item.status) + (item.previous_case_id ? " · 재발 상담" : "");
      info.append(name, dates);
      const actions = document.createElement("div");
      actions.className = "record-actions";
      const closed = ["resolved", "service_declined", "service_submitted"].includes(item.status);
      actions.append(historyButton(closed ? "기록 보기" : "이어가기", () => openCase(item.case_id, "open")));
      if (item.status === "resolved") {
        actions.append(historyButton("문제가 다시 발생했어요", () => openCase(item.case_id, "recur")));
      }
      row.append(info, actions);
      ui["history-list"].append(row);
    }
  } catch (error) {
    ui["history-status"].textContent = error.message;
  }
};

ui["reports-tab"].onclick = async () => {
  show("reports");
  ui["reports-list"].replaceChildren();
  ui["reports-detail"].replaceChildren();
  ui["reports-status"].textContent = "리포트를 불러오고 있습니다.";
  try {
    const {cases} = await api("/api/cases");
    const reports = cases.filter(item => ["resolved", "service_declined", "service_submitted"].includes(item.status));
    ui["reports-status"].textContent = reports.length ? "완료된 상담의 리포트를 확인할 수 있습니다." : "아직 완료된 상담이 없습니다. 상담을 완료하면 리포트를 확인할 수 있습니다.";
    for (const item of reports) {
      const row = document.createElement("li");
      const info = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = [categories[item.category], item.device_name, item.model || washerTypes[item.washer_type]]
        .filter((value, index, values) => value && values.indexOf(value) === index).join(" · ");
      const date = document.createElement("p");
      date.className = "hint";
      date.textContent = formatTime.format(new Date(item.updated_at || item.created_at)) + " · " + (statusNames[item.status] || item.status);
      info.append(name, date);
      const button = historyButton("리포트 보기", async () => {
        button.disabled = true;
        try {
          const data = await post("/api/cases/" + item.case_id + "/open", {});
          if (ui["reports-panel"].hidden) return;
          ui["reports-detail"].append(ui["customer-report"]);
          renderCustomerReport(data.customer_report);
          ui["customer-report"].scrollIntoView({block: "start", behavior: "smooth"});
        } catch (error) { ui["reports-status"].textContent = error.message; }
        finally { button.disabled = false; }
      });
      button.className = "primary report-view-button";
      row.append(info, button);
      ui["reports-list"].append(row);
    }
  } catch (error) { ui["reports-status"].textContent = error.message; }
};

function historyButton(label, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = label;
  button.onclick = action;
  return button;
}

function openCase(caseId, operation) {
  return run(async () => {
    const data = await post("/api/cases/" + caseId + "/" + operation, {});
    resetChat();
    show("chat");
    for (const message of data.history || []) appendMessage(message.text, message.role === "customer", message.illustration);
    fillReportForm(data);
    showReply(data);
    if (data.attachment_names?.length) {
      ui["evidence-description"].textContent += " 저장된 첨부: " + data.attachment_names.join(", ");
    }
  });
}

function fillReportForm(data) {
  ui["evidence-form"].reset();
  ui.detail.value = data.detail || "";
  for (const [name, value] of Object.entries(data.report_fields || {})) {
    const field = ui["evidence-form"].elements.namedItem(name);
    if (!field) continue;
    const date = ui["report-fields"].querySelector('[data-date="' + name + '"]');
    if (date && /^\d{4}-\d{2}-\d{2}$/.test(value)) {
      field.value = "date";
      date.value = value;
      continue;
    }
    field.value = value;
    if (field.matches("select") && !field.value) {
      field.value = "직접 입력";
      ui["report-fields"].querySelector('[data-custom="' + name + '"]').value = value;
    }
  }
  updateCustomFields();
}

function sendMessage(text) {
  if (!currentCase || !text) return;
  return run(async () => {
    const data = await post("/api/cases/" + currentCase.case_id + "/message", {text});
    ui["chat-input"].value = "";
    appendMessage(text, true);
    showReply(data);
    ui.choices.querySelector("button")?.focus({preventScroll: true});
  });
}

ui["chat-form"].onsubmit = event => {
  event.preventDefault();
  return sendMessage(ui["chat-input"].value.trim());
};

function updateCustomFields() {
  for (const input of ui["report-fields"].querySelectorAll("[data-date]")) {
    const select = ui["evidence-form"].elements.namedItem(input.dataset.date);
    input.hidden = input.disabled = select.value !== "date";
  }
  for (const input of ui["report-fields"].querySelectorAll("[data-custom]")) {
    const select = ui["evidence-form"].elements.namedItem(input.dataset.custom);
    input.hidden = input.disabled = select.value !== "직접 입력";
    input.required = !input.disabled && !ui["report-fields"].hidden;
  }
}

ui["report-fields"].addEventListener("change", updateCustomFields);

function renderFiles() {
  ui["file-previews"].replaceChildren();
  for (const entry of selectedFiles) {
    const item = document.createElement("li");
    item.textContent = entry.file.name + (entry.uploaded ? " · 저장됨" : " ");
    const [kind] = entry.file.type.split("/");
    if (["image", "video", "audio"].includes(kind)) {
      const preview = document.createElement(kind === "image" ? "img" : kind);
      if (kind === "image") preview.alt = "첨부 사진 미리보기";
      else preview.controls = true;
      preview.src = entry.url;
      item.append(preview);
    }
    if (!entry.uploaded) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "secondary";
      remove.textContent = "제외";
      remove.onclick = () => {
        if (busy) return;
        selectedFiles = selectedFiles.filter(candidate => candidate !== entry);
        URL.revokeObjectURL(entry.url);
        renderFiles();
      };
      item.append(remove);
    }
    ui["file-previews"].append(item);
  }
}

ui.files.onchange = () => {
  if (busy) return;
  const added = [...ui.files.files];
  ui.files.value = "";
  addFiles(added);
};

function addFiles(added) {
  const supported = /\.(jpe?g|png|webp|mp4|mov|webm|wav|mp3|m4a|ogg)$/i;
  if (attachmentCount() + added.length > 5 || added.some(file =>
    !supported.test(file.name) || file.size === 0 || file.size > maxMediaBytes)) {
    ui["chat-status"].textContent = "지원하는 형식의 파일을 최대 5개, 각 25MB 이하로 선택해 주세요.";
    return;
  }
  ui["chat-status"].textContent = "";
  selectedFiles.push(...added.map(file => ({file, url: URL.createObjectURL(file), uploaded: false})));
  renderFiles();
}

function attachmentCount() {
  return (currentCase?.media?.length || 0) + selectedFiles.length;
}

function closeCapture() {
  const session = capture;
  capture = null;
  if (session) {
    if (session.recorder?.state === "recording") session.recorder.stop();
    session.stream?.getTracks().forEach(track => track.stop());
    clearTimeout(session.timer);
  }
  ui["capture-preview"].srcObject = null;
  ui["capture-preview"].hidden = true;
  ui["capture-session"].hidden = true;
  ui["capture-status"].textContent = "";
}

function captureError(error) {
  closeCapture();
  const messages = {
    NotAllowedError: "카메라 또는 마이크 사용 권한이 허용되지 않았어요.",
    NotFoundError: "사용할 수 있는 카메라 또는 마이크가 없어요.",
    NotReadableError: "카메라 또는 마이크가 다른 앱에서 사용 중이거나 연결되지 않았어요.",
  };
  ui["capture-status"].textContent = (messages[error.name] || "이 브라우저에서 촬영 또는 녹음을 시작하지 못했어요.") +
    " 기존 파일은 선택해서 첨부할 수 있어요.";
}

async function beginCapture(kind) {
  if (busy || capture) return;
  if (attachmentCount() >= 5) {
    ui["capture-status"].textContent = "한 상담에 최대 5개까지 첨부할 수 있어요.";
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || (kind !== "photo" && !window.MediaRecorder)) {
    ui["capture-status"].textContent = "촬영·녹음을 지원하는 브라우저에서 HTTPS 또는 로컬 주소로 접속해 주세요. 기존 파일은 첨부할 수 있어요.";
    return;
  }
  const session = {kind};
  capture = session;
  ui["capture-session"].hidden = false;
  ui["capture-confirm"].disabled = true;
  ui["capture-status"].textContent = "브라우저의 카메라·마이크 권한을 확인해 주세요.";
  const camera = {facingMode: {ideal: "environment"}, width: {ideal: 1280}, height: {ideal: 720}};
  try {
    try {
      session.stream = await navigator.mediaDevices.getUserMedia({
        audio: kind !== "photo", video: kind === "audio" ? false : camera,
      });
    } catch (error) {
      if (capture !== session || kind !== "video" || error.name !== "NotFoundError") throw error;
      session.stream = await navigator.mediaDevices.getUserMedia({audio: false, video: camera});
    }
    if (capture !== session) {
      session.stream.getTracks().forEach(track => track.stop());
      return;
    }
    if (kind !== "audio") {
      ui["capture-preview"].srcObject = session.stream;
      ui["capture-preview"].hidden = false;
      await ui["capture-preview"].play();
    }
    if (capture !== session) return;
    ui["capture-confirm"].textContent = kind === "photo" ? "사진 찍기" : kind === "audio" ? "녹음 시작" : "녹화 시작";
    ui["capture-confirm"].disabled = false;
    ui["capture-status"].textContent = "준비됐어요. 촬영 또는 녹화를 시작해 주세요.";
  } catch (error) {
    if (capture === session) captureError(error);
  }
}

function addRecording(session, blob) {
  const extensions = {"image/jpeg": "jpg", "audio/mp4": "m4a", "video/mp4": "mp4",
    "audio/webm": "webm", "video/webm": "webm", "audio/ogg": "ogg"};
  const labels = {photo: "증상사진", video: "증상영상", audio: "증상녹음"};
  const mime = blob.type.split(";")[0];
  if (capture !== session) return;
  closeCapture();
  if (!extensions[mime] || !blob.size || blob.size > maxMediaBytes) {
    ui["capture-status"].textContent = "촬영·녹음 자료를 첨부하지 못했어요. 25MB 이하로 다시 촬영·녹음하거나 기존 파일을 선택해 주세요.";
    return;
  }
  addFiles([new File([blob], labels[session.kind] + "-" + Date.now() + "." + extensions[mime], {type: mime})]);
  ui["capture-status"].textContent = "자료를 추가했어요. 아래에서 미리 확인하거나 제외할 수 있어요.";
}

function confirmCapture() {
  const session = capture;
  if (!session?.stream || busy) return;
  if (session.kind === "photo") {
    const video = ui["capture-preview"];
    if (!video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    ui["capture-confirm"].disabled = true;
    canvas.toBlob(blob => {
      if (blob) addRecording(session, blob);
      else if (capture === session) captureError(new Error());
    }, "image/jpeg", .9);
    return;
  }
  if (session.recorder?.state === "recording") {
    ui["capture-confirm"].disabled = true;
    session.recorder.stop();
    return;
  }
  try {
    const formats = session.kind === "audio" ? ["audio/webm", "audio/mp4", "audio/ogg"] : ["video/webm", "video/mp4"];
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw new Error("Unsupported media format");
    const recorder = new MediaRecorder(session.stream, {mimeType});
    session.recorder = recorder;
    const chunks = [];
    let bytes = 0;
    recorder.ondataavailable = event => {
      bytes += event.data.size;
      if (bytes > maxMediaBytes && capture === session) {
        closeCapture();
        ui["capture-status"].textContent = "25MB 제한을 넘었어요. 더 짧게 다시 촬영·녹음해 주세요.";
      } else if (event.data.size) {
        chunks.push(event.data);
      }
    };
    recorder.onerror = event => { if (capture === session) captureError(event.error || new Error()); };
    recorder.onstop = () => addRecording(session, new Blob(chunks, {type: recorder.mimeType || mimeType}));
    recorder.start(1000);
    session.timer = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 60_000);
    ui["capture-confirm"].textContent = "중지하고 첨부";
    ui["capture-status"].textContent = "기록 중입니다. 최대 60초까지 기록합니다.";
  } catch (error) {
    captureError(error);
  }
}

ui["capture-audio"].onclick = () => beginCapture("audio");
ui["capture-photo"].onclick = () => beginCapture("photo");
ui["capture-video"].onclick = () => beginCapture("video");
ui["capture-confirm"].onclick = confirmCapture;
ui["capture-cancel"].onclick = closeCapture;
window.addEventListener("pagehide", closeCapture);

ui["evidence-form"].onsubmit = event => {
  event.preventDefault();
  const detail = ui.detail.value.trim();
  if (!currentCase || (!detail && (editingReport || currentCase.status !== "collecting_attachments"))) return;
  if (capture) {
    ui["capture-status"].textContent = "촬영이나 녹음을 끝낸 뒤 다음 단계로 진행해 주세요.";
    return;
  }
  const payload = {...Object.fromEntries(new FormData(ui["evidence-form"])), detail};
  delete payload.files;
  for (const input of ui["report-fields"].querySelectorAll("[data-date]:not(:disabled)")) {
    payload[input.dataset.date] = input.value;
  }
  for (const input of ui["report-fields"].querySelectorAll("[data-custom]:not(:disabled)")) {
    payload[input.dataset.custom] = input.value.trim();
  }
  return run(async () => {
    ui.files.disabled = true;
    ui.detail.disabled = true;
    try {
      const root = "/api/cases/" + currentCase.case_id;
      for (const entry of selectedFiles.filter(item => !item.uploaded)) {
        await api(root + "/attachment", {
          method: "POST",
          headers: {"Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(entry.file.name)},
          body: entry.file,
        });
        entry.uploaded = true;
        renderFiles();
      }
      if (editingReport) {
        const updated = await post(root + "/edit-report", payload);
        editingReport = false;
        clearFiles();
        showReply(updated);
        ui["report-save-status"].textContent = "증상 기록을 수정했어요.";
        if (!updated.message) ui["edit-report"].focus();
        return;
      }
      if (currentCase.status === "collecting_report") {
        showReply(await post(root + "/report", payload));
        clearFiles();
        ui.choices.querySelector("button")?.focus({preventScroll: true});
        return;
      }
      if (currentCase.status === "collecting_attachments") {
        showReply(await post(root + "/finish-media", {}));
        clearFiles();
        return;
      }
    } finally {
      ui.files.disabled = false;
      ui.detail.disabled = false;
    }
  });
};

const careMenu = document.querySelector(".care-menu");
careMenu.addEventListener("click", event => {
  if (event.target.closest("nav button")) careMenu.open = false;
});

api("/api/models").then(data => {
  supportedModels = data.models;
  ui["supported-models"].replaceChildren(...supportedModels.map(model => new Option(model, model)));
  ui.supported.textContent = "매뉴얼이 연결된 세탁기 모델 " + supportedModels.length + "개";
  if (currentCase?.model_picker) ui["current-model"].textContent = ui.supported.textContent;
}).catch(() => {});
renderDevices();
// 소리 알림(LG ThinQ)을 누르고 들어오면 주소에 ?sound=<알림 ID>가 붙는다 → 같은 챗봇에서 소리 알림 상담으로 시작한다.
const soundAlert = new URLSearchParams(window.location.search).get("sound");
document.getElementById("videos-tab").onclick = showVideoCatalog;
if (soundAlert) startSoundChat(soundAlert);
else if (new URLSearchParams(window.location.search).has("videos")) showVideoCatalog();
else startChat();
