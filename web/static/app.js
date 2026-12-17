const statusText = document.getElementById("statusText");
const statusErrors = document.getElementById("statusErrors");
const messages = document.getElementById("messages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const chatImageList = document.getElementById("chatImageList");
const chatImageInput = document.getElementById("chatImageInput");
const chatImageButton = document.getElementById("chatImageButton");
const ragToggle = document.getElementById("ragToggle");
const resetButton = document.getElementById("resetButton");
const advisoryMode = document.getElementById("advisoryMode");
const strictMode = document.getElementById("strictMode");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdNumber = document.getElementById("thresholdNumber");
const thresholdHint = document.getElementById("thresholdHint");
const rerankToggle = document.getElementById("rerankToggle");
const memoryToggle = document.getElementById("memoryToggle");
const longTermMemoryToggle = document.getElementById("longTermMemoryToggle");
const memoryPanel = document.getElementById("memoryPanel");
const clearMemoryButton = document.getElementById("clearMemoryButton");
const memoryStatus = document.getElementById("memoryStatus");
const memoryContent = document.getElementById("memoryContent");
const memoryDraftList = document.getElementById("memoryDraftList");
const learningItemList = document.getElementById("learningItemList");
const statWeakCount = document.getElementById("statWeakCount");
const statReviewingCount = document.getElementById("statReviewingCount");
const statMasteredCount = document.getElementById("statMasteredCount");
const addLearningItemForm = document.getElementById("addLearningItemForm");
const newTopicInput = document.getElementById("newTopicInput");
const newTopicOutcome = document.getElementById("newTopicOutcome");
const newTopicNote = document.getElementById("newTopicNote");
const reviewWeakButton = document.getElementById("reviewWeakButton");
const topbarAssistantTitle = document.getElementById("topbarAssistantTitle");
const topbarRagBadge = document.getElementById("topbarRagBadge");
const topbarLtmBadge = document.getElementById("topbarLtmBadge");
const topbarWeakBadge = document.getElementById("topbarWeakBadge");
const composerStatus = document.getElementById("composerStatus");
const assistantSelect = document.getElementById("assistantSelect");
const assistantNameForm = document.getElementById("assistantNameForm");
const assistantName = document.getElementById("assistantName");
const assistantError = document.getElementById("assistantError");
const saveAssistantButton = document.getElementById("saveAssistantButton");
const currentAssistant = assistantSelect.value;
const knowledgePanel = document.getElementById("knowledgePanel");
const kbFileInput = document.getElementById("kbFileInput");
const kbUploadMode = document.getElementById("kbUploadMode");
const uploadFilesButton = document.getElementById("uploadFilesButton");
const fileList = document.getElementById("fileList");
const incrementalBuildButton = document.getElementById("incrementalBuildButton");
const fullBuildButton = document.getElementById("fullBuildButton");
const extractFiguresToggle = document.getElementById("extractFiguresToggle");
const jobStatus = document.getElementById("jobStatus");

let canChat = false;
let canBuild = false;
let activeJobId = null;
let kbSubmitting = false;
let renamingAssistant = false;
let syncingControls = false;
let selectedChatImages = [];

// 阈值实时调节状态：滑动时只本地更新 UI，停顿后再 PATCH，避免高频请求把后端打满。
const THRESHOLD_DEBOUNCE_MS = 250;
const THRESHOLD_FREEZE_MS = 600;
let thresholdDebounceTimer = null;
let pendingThresholdValue = null;
let thresholdLastInteraction = 0;

const mathRenderOptions = {
  delimiters: [
    {left: "$$", right: "$$", display: true},
    {left: "\\(", right: "\\)", display: false},
    {left: "\\[", right: "\\]", display: true},
  ],
  throwOnError: false,
};

const markdownSanitizeOptions = {
  ALLOWED_TAGS: [
    "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3",
    "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "strong",
    "table", "tbody", "td", "th", "thead", "tr", "ul",
  ],
  ALLOWED_ATTR: ["class", "href", "title"],
};

if (typeof marked !== "undefined" && typeof marked.setOptions === "function") {
  marked.setOptions({
    gfm: true,
    breaks: false,
  });
}

function setBusy(isBusy) {
  sendButton.disabled = isBusy || !canChat;
  messageInput.disabled = isBusy || !canChat;
  chatImageButton.disabled = isBusy || !canChat;
  if (reviewWeakButton) {
    reviewWeakButton.disabled = isBusy || !canChat;
  }
  if (composerStatus) {
    composerStatus.textContent = isBusy ? "正在检索与生成回答…" : "";
  }
}

function clearEmptyState() {
  const empty = messages.querySelector(".empty-state");
  if (empty) {
    empty.remove();
  }
}

function renderMath(element) {
  if (typeof renderMathInElement !== "function") {
    return;
  }

  try {
    renderMathInElement(element, mathRenderOptions);
  } catch (error) {
    console.warn("Formula rendering failed", error);
  }
}

function protectMathDelimiters(text) {
  const placeholders = [];
  const normalizedText = String(text || "").replace(/\\\\([()\[\]])/g, "\\$1");
  const protectedText = normalizedText.replace(
    /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)/g,
    (match) => {
      const token = `@@MATH_${placeholders.length}@@`;
      placeholders.push(match.replace(/\\\\([A-Za-z])/g, "\\$1"));
      return token;
    },
  );
  return {protectedText, placeholders};
}

function buildMathRestoredFragment(text, placeholders) {
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  const pattern = /@@MATH_(\d+)@@/g;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > cursor) {
      fragment.appendChild(document.createTextNode(text.slice(cursor, match.index)));
    }
    const math = placeholders[Number(match[1])] || match[0];
    fragment.appendChild(document.createTextNode(math));
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length) {
    fragment.appendChild(document.createTextNode(text.slice(cursor)));
  }
  return fragment;
}

function restoreMathPlaceholders(root, placeholders) {
  if (!placeholders.length) return;

  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  while (walker.nextNode()) {
    textNodes.push(walker.currentNode);
  }

  for (const textNode of textNodes) {
    if (!textNode.parentNode) continue;

    const text = textNode.nodeValue || "";
    if (!text.includes("@@MATH_")) continue;

    const parentElement = textNode.parentElement;
    const inlineCode = parentElement ? parentElement.closest("code") : null;
    if (inlineCode && !inlineCode.closest("pre")) {
      const codeText = inlineCode.textContent || "";
      if (codeText.includes("@@MATH_")) {
        inlineCode.replaceWith(buildMathRestoredFragment(codeText, placeholders));
      }
      continue;
    }

    textNode.parentNode.replaceChild(
      buildMathRestoredFragment(text, placeholders),
      textNode,
    );
  }
}

function hardenMarkdownLinks(root) {
  root.querySelectorAll("a[href]").forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });
}

function renderMarkdown(element, text) {
  if (
    typeof marked === "undefined"
    || typeof marked.parse !== "function"
    || typeof DOMPurify === "undefined"
    || typeof DOMPurify.sanitize !== "function"
  ) {
    element.textContent = text || "";
    return;
  }

  const {protectedText, placeholders} = protectMathDelimiters(text);
  const html = marked.parse(protectedText);
  const safeHtml = DOMPurify.sanitize(html, markdownSanitizeOptions);
  element.innerHTML = safeHtml;
  restoreMathPlaceholders(element, placeholders);
  hardenMarkdownLinks(element);
}

function contentTypeLabel(contentType) {
  if (contentType === "table") return "表格";
  if (contentType === "figure") return "图";
  if (contentType === "text") return "正文";
  return contentType || "来源";
}

function formatCitation(citation, index) {
  const parts = [];
  // 编号与 prompt / 模型回答里使用的 [n] 标记一一对应。
  parts.push(`[${citation.id ?? index + 1}]`);
  if (citation.source) parts.push(citation.source);
  const pageNo = Number(citation.page_no);
  if (Number.isFinite(pageNo) && pageNo > 0) parts.push(`第 ${pageNo} 页`);
  if (citation.table_index != null && !citation.page_no) parts.push(`表 ${citation.table_index}`);
  parts.push(contentTypeLabel(citation.content_type));
  const score = Number(citation.score);
  if (Number.isFinite(score)) parts.push(`score ${score.toFixed(2)}`);
  return parts.join(" · ");
}

function appendCitations(node, citations) {
  const data = (citations || []).filter(Boolean);
  if (!data.length) return;

  const wrapper = document.createElement("div");
  wrapper.className = "message-citations";

  const title = document.createElement("div");
  title.className = "message-citations-title";
  title.textContent = "来源";
  wrapper.appendChild(title);

  const list = document.createElement("div");
  list.className = "message-citations-list";
  data.forEach((citation, index) => {
    const text = formatCitation(citation, index);
    if (!text) return;
    const line = document.createElement("div");
    line.className = "message-citation";
    line.title = text;

    const label = document.createElement("div");
    label.textContent = text;
    line.appendChild(label);

    const imageUrl = citation && citation.image_url;
    if (imageUrl) {
      const thumb = document.createElement("a");
      thumb.className = "message-citation-thumb";
      thumb.href = imageUrl;
      thumb.target = "_blank";
      thumb.rel = "noopener noreferrer";
      const img = document.createElement("img");
      img.src = imageUrl;
      img.loading = "lazy";
      img.alt = `figure ${index + 1}`;
      thumb.appendChild(img);
      line.appendChild(thumb);
    }

    list.appendChild(line);
  });
  wrapper.appendChild(list);
  node.appendChild(wrapper);
}

function appendMessage(role, text, status, citations) {
  clearEmptyState();
  const node = document.createElement("div");
  node.className = `message ${role}`;

  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = role === "user" ? "你" : "助手";
  node.appendChild(meta);

  const body = document.createElement("div");
  body.className = "message-body";
  if (role === "assistant") {
    renderMarkdown(body, text);
  } else {
    body.textContent = text || "";
  }
  node.appendChild(body);

  if (status) {
    const statusNode = document.createElement("div");
    statusNode.className = `message-status ${status.warn ? "warn" : ""}`;
    statusNode.textContent = status.text;
    node.appendChild(statusNode);
  }

  if (role === "assistant") {
    appendCitations(node, citations);
  }

  messages.appendChild(node);
  renderMath(body);
  messages.scrollTop = messages.scrollHeight;
}

function renderSelectedChatImages() {
  chatImageList.innerHTML = "";
  chatImageList.classList.toggle("has-images", selectedChatImages.length > 0);

  selectedChatImages.forEach((file, index) => {
    const chip = document.createElement("div");
    chip.className = "chat-image-chip";

    const preview = document.createElement("img");
    preview.alt = file.name;
    preview.src = URL.createObjectURL(file);
    preview.addEventListener("load", () => URL.revokeObjectURL(preview.src), {once: true});

    const name = document.createElement("div");
    name.className = "chat-image-name";
    name.title = file.name;
    name.textContent = file.name;

    const remove = document.createElement("button");
    remove.className = "icon-button";
    remove.type = "button";
    remove.title = "移除图片";
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      selectedChatImages.splice(index, 1);
      renderSelectedChatImages();
    });

    chip.appendChild(preview);
    chip.appendChild(name);
    chip.appendChild(remove);
    chatImageList.appendChild(chip);
  });
}

function clearSelectedChatImages() {
  selectedChatImages = [];
  chatImageInput.value = "";
  renderSelectedChatImages();
}

async function fetchJson(url, options = {}) {
  const headers = options.body instanceof FormData ? {} : {"Content-Type": "application/json"};
  const endpoint = new URL(url, window.location.href);
  if (!endpoint.pathname.startsWith("/api/assistants")) {
    endpoint.searchParams.set("assistant", currentAssistant);
  }
  const response = await fetch(endpoint, {
    headers,
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.join("\n") : data.detail;
    const error = new Error(detail || "请求失败");
    error.status = response.status;
    throw error;
  }
  return data;
}

function openAssistant(id) {
  const url = new URL(window.location.href);
  if (id === "default") {
    url.searchParams.delete("assistant");
  } else {
    url.searchParams.set("assistant", id);
  }
  window.location.assign(url);
}

function showAssistantNameForm(rename) {
  renamingAssistant = rename;
  assistantName.value = rename ? assistantSelect.selectedOptions[0].textContent : "";
  assistantError.textContent = "";
  assistantNameForm.hidden = false;
  assistantName.focus();
  assistantName.select();
}

async function saveAssistant(event) {
  event.preventDefault();
  const name = assistantName.value.trim();
  if (!name) {
    assistantError.textContent = "请输入助手名称";
    return;
  }
  const endpoint = renamingAssistant ? `/api/assistants/${encodeURIComponent(currentAssistant)}` : "/api/assistants";
  saveAssistantButton.disabled = true;
  assistantError.textContent = "";
  try {
    const data = await fetchJson(endpoint, {
      method: renamingAssistant ? "PATCH" : "POST",
      body: JSON.stringify({name}),
    });
    if (renamingAssistant) {
      assistantSelect.selectedOptions[0].textContent = data.name;
      assistantNameForm.hidden = true;
    } else {
      openAssistant(data.id);
    }
  } catch (error) {
    assistantError.textContent = error.message;
  } finally {
    saveAssistantButton.disabled = false;
  }
}

function renderStatus(data) {
  canChat = Boolean(data.can_chat);
  canBuild = Boolean(data.can_build);

  const runtime = data.runtime_status;
  const last = runtime && runtime.last_retrieval ? runtime.last_retrieval : null;
  const lines = [
    `聊天: ${canChat ? "可用" : "不可用"}`,
    `构建: ${canBuild ? "可用" : "不可用"}`,
    `RAG: ${ragToggle.checked ? "on" : "off"}`,
  ];
  if (runtime) {
    lines.push(`盲区策略: ${runtime.low_confidence_mode}`);
    lines.push(`允许通用回答: ${runtime.low_confidence_allow_general ? "on" : "off"}`);
    lines.push(`相关度阈值: ${Number(runtime.relevance_threshold).toFixed(2)}`);
    lines.push(`重排: ${runtime.rerank_enabled ? "on" : "off"}`);
    lines.push(runtime.memory_enabled
      ? `连续对话：${runtime.history_turns}/${runtime.history_limit} 轮${runtime.has_memory_summary ? "，含较早对话的压缩上下文" : ""}`
      : "连续对话：关");
    lines.push(`长期记忆: ${runtime.long_term_memory_enabled ? "on" : "off"} / 知识点 ${runtime.learning_memory_count || 0} / 草稿 ${runtime.long_term_memory_draft_count || 0}`);
  }
  if (last) {
    const degraded = last.rerank_degraded ? " / 重排降级" : "";
    const failed = last.retrieval_failed ? " / 检索失败" : "";
    const low = last.is_low_confidence ? " / 低相关" : "";
    lines.push(`最近检索: ${last.retrieved_k} 条 / max ${Number(last.max_score).toFixed(3)}${low}${failed}${degraded}`);
  }
  statusText.textContent = lines.join("\n");

  if (topbarAssistantTitle && assistantSelect.selectedOptions[0]) {
    topbarAssistantTitle.textContent = assistantSelect.selectedOptions[0].textContent;
  }
  if (topbarRagBadge) {
    topbarRagBadge.textContent = ragToggle.checked ? "RAG 开启" : "RAG 关闭";
    topbarRagBadge.className = ragToggle.checked ? "badge accent" : "badge";
  }
  if (topbarLtmBadge && runtime) {
    const ltmOn = Boolean(runtime.long_term_memory_enabled);
    topbarLtmBadge.textContent = ltmOn ? "长期记忆开启" : "长期记忆关闭（对照模式）";
    topbarLtmBadge.className = ltmOn ? "badge ok" : "badge warn";
  }
  if (topbarWeakBadge && runtime) {
    const weakCount = Number(runtime.learning_memory_weak_count || 0);
    topbarWeakBadge.textContent = `薄弱项 ${weakCount}`;
    topbarWeakBadge.className = weakCount > 0 ? "badge danger" : "badge";
  }

  syncingControls = true;
  if (runtime) {
    advisoryMode.checked = runtime.low_confidence_mode === "advisory";
    strictMode.checked = runtime.low_confidence_mode === "strict";
    rerankToggle.checked = Boolean(runtime.rerank_enabled);
    memoryToggle.checked = Boolean(runtime.memory_enabled);
    if (longTermMemoryToggle) {
      longTermMemoryToggle.checked = Boolean(runtime.long_term_memory_enabled);
    }
    // 用户正在拖动或刚改完数字框时不要把后端值刷回来覆盖输入。
    const isInteractingWithThreshold =
      pendingThresholdValue !== null
      || document.activeElement === thresholdNumber
      || document.activeElement === thresholdSlider
      || Date.now() - thresholdLastInteraction < THRESHOLD_FREEZE_MS;
    if (!isInteractingWithThreshold) {
      const value = clampThreshold(runtime.relevance_threshold);
      thresholdSlider.value = String(value);
      thresholdNumber.value = formatThreshold(value);
      updateThresholdHint(value, runtime.low_confidence_mode);
    }
  }
  advisoryMode.disabled = !canChat;
  strictMode.disabled = !canChat;
  rerankToggle.disabled = !canChat;
  memoryToggle.disabled = !canChat;
  if (longTermMemoryToggle) {
    longTermMemoryToggle.disabled = !canChat;
  }
  thresholdSlider.disabled = !canChat;
  thresholdNumber.disabled = !canChat;
  syncingControls = false;

  const errors = [...(data.chat_errors || []), ...(data.build_errors || [])];
  statusErrors.textContent = [...new Set(errors)].join("\n");
  setBusy(false);
  refreshKbControls();
  resetButton.disabled = !canChat;
  clearMemoryButton.disabled = false;
}

function refreshKbControls() {
  const busy = kbSubmitting || Boolean(activeJobId);
  for (const button of [uploadFilesButton, incrementalBuildButton, fullBuildButton, ...fileList.querySelectorAll("button")]) {
    button.disabled = busy || !canBuild;
  }
  for (const field of [kbFileInput, kbUploadMode, extractFiguresToggle]) {
    field.disabled = busy;
  }
}

function formatFileSize(size) {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function kbFileUrl(path) {
  return path.split("/").map(encodeURIComponent).join("/");
}

function renderFileList(files) {
  fileList.innerHTML = "";
  if (!files.length) {
    fileList.textContent = "暂无资料";
    return;
  }

  for (const file of files) {
    const item = document.createElement("div");
    item.className = "file-item";

    const text = document.createElement("div");
    const name = document.createElement("div");
    name.className = "file-name";
    name.title = file.path;
    name.textContent = file.path;
    const meta = document.createElement("div");
    meta.className = "file-meta";
    meta.textContent = formatFileSize(file.size);
    text.appendChild(name);
    text.appendChild(meta);

    const remove = document.createElement("button");
    remove.className = "icon-button";
    remove.type = "button";
    remove.title = "删除";
    remove.textContent = "×";
    remove.addEventListener("click", () => deleteKbFile(file.path));

    item.appendChild(text);
    item.appendChild(remove);
    fileList.appendChild(item);
  }
}

function cleanJobMessage(message) {
  return String(message || "")
    .replace(/=+/g, "")
    .trim();
}

function renderJobStatus(status, messages = [], error = null) {
  jobStatus.innerHTML = "";
  const summary = document.createElement("div");
  summary.className = "job-summary";
  summary.textContent = status;
  jobStatus.appendChild(summary);

  const cleaned = messages.map(cleanJobMessage).filter(Boolean);
  if (error) cleaned.push(`错误: ${error}`);
  if (!cleaned.length) return;

  const log = document.createElement("div");
  log.className = "job-log";
  for (const line of cleaned) {
    const node = document.createElement("div");
    node.className = "job-line";
    node.title = line;
    node.textContent = line;
    log.appendChild(node);
  }
  jobStatus.appendChild(log);
  jobStatus.scrollTop = jobStatus.scrollHeight;
}

function renderLearningItems(items, summary) {
  const stats = summary || {total: 0, weak_count: 0, reviewing_count: 0, mastered_count: 0};
  if (statWeakCount) statWeakCount.textContent = String(stats.weak_count || 0);
  if (statReviewingCount) statReviewingCount.textContent = String(stats.reviewing_count || 0);
  if (statMasteredCount) statMasteredCount.textContent = String(stats.mastered_count || 0);
  if (!learningItemList) return;

  learningItemList.innerHTML = "";
  if (!items || !items.length) {
    learningItemList.textContent = "暂无结构化知识点记录，可在上方手动打卡，或在对话中反馈“XX我还不会 / 已掌握”。";
    return;
  }

  for (const item of items) {
    const mastery = item.mastery || "reviewing";
    const card = document.createElement("div");
    card.className = `learning-card ${mastery}`;

    const head = document.createElement("div");
    head.className = "learning-card-head";
    const topic = document.createElement("div");
    topic.className = "learning-topic";
    topic.textContent = item.topic;
    const badge = document.createElement("span");
    badge.className = `badge ${mastery === "weak" ? "danger" : (mastery === "mastered" ? "ok" : "warn")}`;
    badge.textContent = `${item.mastery_label || mastery} · ${(Number(item.weight || 0) * 100).toFixed(0)}%`;
    head.append(topic, badge);

    const track = document.createElement("div");
    track.className = "weight-track";
    const fill = document.createElement("div");
    fill.className = `weight-fill ${mastery}`;
    fill.style.width = `${Math.max(8, Math.min(100, Math.round(Number(item.weight || 0) * 100)))}%`;
    track.append(fill);

    const meta = document.createElement("div");
    meta.className = "learning-meta";
    const datePart = item.last_reviewed_at ? String(item.last_reviewed_at).slice(0, 10) : "未复习";
    meta.textContent = `对 ${item.correct_count || 0} 次 · 错 ${item.wrong_count || 0} 次 · 权重 ${Number(item.weight || 0).toFixed(2)} · ${datePart}`;

    card.append(head, track, meta);

    if (item.note) {
      const note = document.createElement("div");
      note.className = "learning-note";
      note.textContent = item.note;
      card.append(note);
    }

    const actions = document.createElement("div");
    actions.className = "learning-actions";

    const correctBtn = document.createElement("button");
    correctBtn.className = "secondary-button compact-button";
    correctBtn.type = "button";
    correctBtn.textContent = "✓ 对 +1";
    correctBtn.addEventListener("click", () => reviewLearningItem(item.id, "correct"));

    const wrongBtn = document.createElement("button");
    wrongBtn.className = "secondary-button compact-button";
    wrongBtn.type = "button";
    wrongBtn.textContent = "✗ 错 +1";
    wrongBtn.addEventListener("click", () => reviewLearningItem(item.id, "wrong"));

    const editBtn = document.createElement("button");
    editBtn.className = "secondary-button compact-button";
    editBtn.type = "button";
    editBtn.textContent = "✎ 纠错";

    const delBtn = document.createElement("button");
    delBtn.className = "icon-button";
    delBtn.type = "button";
    delBtn.title = "删除该条记忆";
    delBtn.textContent = "×";
    delBtn.addEventListener("click", () => deleteLearningItem(item.id));

    actions.append(correctBtn, wrongBtn, editBtn, delBtn);
    card.append(actions);

    // 内联记忆纠错表单（支持修正掌握状态、对错次数与备注）
    const editBox = document.createElement("form");
    editBox.className = "learning-edit-box";
    editBox.hidden = true;

    const editMastery = document.createElement("select");
    editMastery.className = "dark-select";
    for (const [val, label] of [["weak", "薄弱（优先复习）"], ["reviewing", "复习中"], ["mastered", "已掌握"]]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (val === mastery) opt.selected = true;
      editMastery.append(opt);
    }

    const countsRow = document.createElement("div");
    countsRow.className = "button-row";
    const editCorrect = document.createElement("input");
    editCorrect.className = "dark-input";
    editCorrect.type = "number";
    editCorrect.min = "0";
    editCorrect.value = String(item.correct_count || 0);
    editCorrect.title = "答对次数";
    const editWrong = document.createElement("input");
    editWrong.className = "dark-input";
    editWrong.type = "number";
    editWrong.min = "0";
    editWrong.value = String(item.wrong_count || 0);
    editWrong.title = "答错次数";
    countsRow.append(editCorrect, editWrong);

    const editNote = document.createElement("input");
    editNote.className = "dark-input";
    editNote.type = "text";
    editNote.maxLength = 200;
    editNote.value = item.note || "";
    editNote.placeholder = "纠错备注";

    const editActions = document.createElement("div");
    editActions.className = "button-row";
    const saveEdit = document.createElement("button");
    saveEdit.className = "primary-button compact-button";
    saveEdit.type = "submit";
    saveEdit.textContent = "保存纠错";
    const cancelEdit = document.createElement("button");
    cancelEdit.className = "secondary-button compact-button";
    cancelEdit.type = "button";
    cancelEdit.textContent = "取消";
    cancelEdit.addEventListener("click", () => { editBox.hidden = true; });
    editActions.append(saveEdit, cancelEdit);

    editBox.append(editMastery, countsRow, editNote, editActions);
    editBox.addEventListener("submit", async (event) => {
      event.preventDefault();
      await correctLearningItem(item.id, {
        mastery: editMastery.value,
        correct_count: Number(editCorrect.value || 0),
        wrong_count: Number(editWrong.value || 0),
        note: editNote.value.trim(),
      });
    });

    editBtn.addEventListener("click", () => {
      editBox.hidden = !editBox.hidden;
    });

    card.append(editBox);
    learningItemList.append(card);
  }
}

function renderMemory(data) {
  if (!data.enabled) {
    memoryStatus.textContent = "长期记忆已关闭（对照模式：已存数据保留，重新开启即恢复注入）";
    memoryContent.textContent = "（长期记忆已关闭）";
    memoryDraftList.textContent = "（长期记忆已关闭）";
    renderLearningItems([], {total: 0, weak_count: 0, reviewing_count: 0, mastered_count: 0});
    return;
  }

  const drafts = data.drafts || [];
  const learningItems = data.learning_items || [];
  renderLearningItems(learningItems, data.learning_summary);
  memoryStatus.textContent = `知识点记录: ${learningItems.length} 条 · 待确认草稿: ${drafts.length} 条`;
  memoryContent.textContent = data.confirmed_markdown || "（暂无已确认长期记忆）";

  memoryDraftList.innerHTML = "";
  if (!drafts.length) {
    memoryDraftList.textContent = "（暂无待确认草稿）";
    return;
  }

  for (const draft of drafts) {
    const item = document.createElement("div");
    item.className = "memory-draft-item";

    const body = document.createElement("div");
    body.className = "memory-draft-body";

    const meta = document.createElement("div");
    meta.className = "memory-draft-meta";
    meta.textContent = `${draft.id} · ${draft.category}`;

    const content = document.createElement("div");
    content.className = "memory-draft-content";
    content.textContent = draft.content;

    body.appendChild(meta);
    body.appendChild(content);

    const actions = document.createElement("div");
    actions.className = "memory-draft-actions";

    const approve = document.createElement("button");
    approve.className = "secondary-button compact-button";
    approve.type = "button";
    approve.textContent = "确认";
    approve.addEventListener("click", () => approveMemoryDraft(draft.id));

    const discard = document.createElement("button");
    discard.className = "secondary-button compact-button";
    discard.type = "button";
    discard.textContent = "丢弃";
    discard.addEventListener("click", () => discardMemoryDraft(draft.id));

    actions.appendChild(approve);
    actions.appendChild(discard);
    item.appendChild(body);
    item.appendChild(actions);
    memoryDraftList.appendChild(item);
  }
}

async function addLearningItem(event) {
  event.preventDefault();
  const topic = newTopicInput ? newTopicInput.value.trim() : "";
  if (!topic) return;
  const outcome = newTopicOutcome ? newTopicOutcome.value : "wrong";
  const note = newTopicNote ? newTopicNote.value.trim() : "";
  memoryStatus.textContent = "正在记录知识点...";
  try {
    const data = await fetchJson("/api/memory/items", {
      method: "POST",
      body: JSON.stringify({topic, outcome, note}),
    });
    if (newTopicInput) newTopicInput.value = "";
    if (newTopicNote) newTopicNote.value = "";
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function reviewLearningItem(itemId, outcome) {
  memoryStatus.textContent = "正在更新复习记录...";
  try {
    const data = await fetchJson(`/api/memory/items/${encodeURIComponent(itemId)}/review`, {
      method: "POST",
      body: JSON.stringify({outcome}),
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function correctLearningItem(itemId, payload) {
  memoryStatus.textContent = "正在保存记忆纠错...";
  try {
    const data = await fetchJson(`/api/memory/items/${encodeURIComponent(itemId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function deleteLearningItem(itemId) {
  memoryStatus.textContent = "正在删除记录...";
  try {
    const data = await fetchJson(`/api/memory/items/${encodeURIComponent(itemId)}`, {
      method: "DELETE",
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function loadMemory() {
  if (!memoryPanel.open) return;
  memoryStatus.textContent = "memory 加载中...";
  try {
    const data = await fetchJson("/api/memory");
    renderMemory(data);
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function approveMemoryDraft(id) {
  memoryStatus.textContent = "正在确认 memory 草稿...";
  try {
    const data = await fetchJson(`/api/memory/drafts/${encodeURIComponent(id)}/approve`, {
      method: "POST",
      body: "{}",
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function discardMemoryDraft(id) {
  memoryStatus.textContent = "正在丢弃 memory 草稿...";
  try {
    const data = await fetchJson(`/api/memory/drafts/${encodeURIComponent(id)}/discard`, {
      method: "POST",
      body: "{}",
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function clearMemory() {
  if (!window.confirm("确认清空长期 memory？这不会重置当前对话。")) {
    return;
  }

  memoryStatus.textContent = "正在清空 memory...";
  try {
    const data = await fetchJson("/api/memory/clear", {
      method: "POST",
      body: "{}",
    });
    renderMemory(data.memory);
    await loadStatus();
  } catch (error) {
    memoryStatus.textContent = error.message;
  }
}

async function loadKbFiles() {
  if (!knowledgePanel.open) return;
  try {
    const data = await fetchJson("/api/kb/files");
    renderFileList(data.files || []);
    if (!activeJobId && data.active_job_id) followJob(data.active_job_id);
    refreshKbControls();
  } catch (error) {
    fileList.textContent = error.message;
  }
}

async function loadStatus() {
  try {
    const data = await fetchJson("/api/status");
    renderStatus(data);
  } catch (error) {
    canChat = false;
    canBuild = false;
    statusText.textContent = "状态加载失败";
    statusErrors.textContent = error.message;
    setBusy(false);
    refreshKbControls();
  }
}

async function sendMessage(text) {
  const images = [...selectedChatImages];
  const displayText = text || "（图片）";
  const imageStatus = images.length ? {text: `${images.length} 张图片`, warn: false} : null;
  appendMessage("user", displayText, imageStatus);
  setBusy(true);
  try {
    let body;
    if (images.length) {
      body = new FormData();
      body.append("message", text);
      body.append("use_rag", ragToggle.checked ? "true" : "false");
      images.forEach((file) => body.append("images", file));
    }
    const data = await fetchJson("/api/chat", images.length ? {
      method: "POST",
      body,
    } : {
      method: "POST",
      body: JSON.stringify({message: text, use_rag: ragToggle.checked}),
    });
    clearSelectedChatImages();
    const status = [];
    if (data.answer_status === "unverified") status.push("未经课程资料核验");
    if (data.answer_status === "invalid_citations") status.push("引用校验失败");
    if (data.answer_status === "insufficient_evidence") status.push("课程依据不足");
    if (data.runtime_status?.last_retrieval?.index_identity_verified === false) {
      status.push("旧索引的 Embedding 身份待确认");
    }
    if (data.retrieval_failed) status.push("检索失败");
    if (data.low_confidence) status.push("低相关度");
    if (data.error) status.push("模型错误");
    appendMessage("assistant", data.answer, status.length ? {
      text: status.join(" / "),
      warn: Boolean(data.retrieval_failed || data.error || data.answer_status === "invalid_citations"),
    } : null, data.citations || []);
    await loadStatus();
    await loadMemory();
  } catch (error) {
    appendMessage("assistant", error.message, {text: "请求失败", warn: true});
  } finally {
    setBusy(false);
    messageInput.focus();
  }
}

async function resetConversation() {
  try {
    await fetchJson("/api/reset", {method: "POST", body: "{}"});
    messages.innerHTML = '<div class="empty-state"><div class="empty-title">开始提问</div><div class="empty-subtitle">会话已重置。</div></div>';
    await loadStatus();
  } catch (error) {
    statusErrors.textContent = error.message;
  }
}

async function updateSessionSettings(settings) {
  if (!canChat || syncingControls) return;
  try {
    await fetchJson("/api/session/settings", {
      method: "PATCH",
      body: JSON.stringify(settings),
    });
    await loadStatus();
  } catch (error) {
    statusErrors.textContent = error.message;
    await loadStatus();
  }
}

function clampThreshold(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0.7;
  return Math.min(1, Math.max(0, num));
}

function formatThreshold(value) {
  return clampThreshold(value).toFixed(2);
}

function updateThresholdHint(value, mode) {
  const v = clampThreshold(value);
  // 给个直觉提示：对当前 embedding 模型来说，<0.6 几乎是噪声基线。
  let level = "适中";
  if (v < 0.55) level = "偏松（容易把无关资料当作命中）";
  else if (v < 0.65) level = "宽松";
  else if (v < 0.78) level = "适中";
  else if (v < 0.9) level = "严格";
  else level = "极严";
  const modeLabel = mode === "strict" ? "严格未命中" : "通用回答";
  thresholdHint.textContent = `${level} · ${modeLabel}`;
}

function commitThreshold(value) {
  const v = clampThreshold(value);
  pendingThresholdValue = v;
  thresholdLastInteraction = Date.now();
  if (thresholdDebounceTimer !== null) {
    clearTimeout(thresholdDebounceTimer);
  }
  thresholdDebounceTimer = setTimeout(async () => {
    thresholdDebounceTimer = null;
    const target = pendingThresholdValue;
    pendingThresholdValue = null;
    if (target === null) return;
    await updateSessionSettings({relevance_threshold: target});
  }, THRESHOLD_DEBOUNCE_MS);
}

async function uploadKbFiles() {
  if (!canBuild || kbSubmitting || activeJobId) return;
  const files = Array.from(kbFileInput.files || []);
  if (!files.length) {
    renderJobStatus("请选择文件");
    return;
  }

  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  form.append("mode", kbUploadMode.value);
  form.append("extract_figures", String(extractFiguresToggle.checked));

  kbSubmitting = true;
  refreshKbControls();
  renderJobStatus("正在上传资料…");
  try {
    const job = await fetchJson("/api/kb/files", {
      method: "POST",
      body: form,
    });
    kbFileInput.value = "";
    kbUploadMode.value = "append";
    followJob(job.job_id);
  } catch (error) {
    renderJobStatus("上传失败", [], error.message);
  } finally {
    kbSubmitting = false;
    refreshKbControls();
  }
}

async function deleteKbFile(path) {
  if (!canBuild || kbSubmitting || activeJobId) return;
  kbSubmitting = true;
  refreshKbControls();
  renderJobStatus("正在移除资料…");
  try {
    const query = new URLSearchParams({rebuild: "true", extract_figures: String(extractFiguresToggle.checked)});
    const job = await fetchJson(`/api/kb/files/${kbFileUrl(path)}?${query}`, {method: "DELETE"});
    followJob(job.job_id);
  } catch (error) {
    renderJobStatus("移除失败", [], error.message);
  } finally {
    kbSubmitting = false;
    refreshKbControls();
  }
}

async function startBuild(clearExisting) {
  if (!canBuild || kbSubmitting || activeJobId) return;
  kbSubmitting = true;
  refreshKbControls();
  renderJobStatus("任务创建中...");
  try {
    const data = await fetchJson("/api/kb/build", {
      method: "POST",
      body: JSON.stringify({
        input_dir: "data/raw",
        incremental: !clearExisting,
        clear_existing: clearExisting,
        use_ocr: false,
        extract_figures: Boolean(extractFiguresToggle && extractFiguresToggle.checked),
      }),
    });
    followJob(data.job_id);
  } catch (error) {
    renderJobStatus("任务创建失败", [], error.message);
  } finally {
    kbSubmitting = false;
    refreshKbControls();
  }
}

function followJob(jobId) {
  activeJobId = jobId;
  refreshKbControls();
  pollJob(jobId);
}

async function pollJob(jobId) {
  try {
    const data = await fetchJson(`/api/kb/jobs/${jobId}`);
    if (activeJobId !== jobId) return;
    const labels = {queued: "等待建库", running: "正在更新知识库", done: "知识库已更新", failed: "更新失败"};
    renderJobStatus(labels[data.status], data.messages || [], data.error);
    if (data.status === "done" || data.status === "failed") {
      activeJobId = null;
      refreshKbControls();
      await Promise.all([loadKbFiles(), loadStatus()]);
    } else {
      setTimeout(() => pollJob(jobId), 900);
    }
  } catch (error) {
    if (error.status === 404) {
      activeJobId = null;
      renderJobStatus("建库任务已结束或服务已重启");
      refreshKbControls();
      await loadKbFiles();
      return;
    }
    renderJobStatus("正在重新连接建库任务", [], error.message);
    if (activeJobId === jobId) setTimeout(() => pollJob(jobId), 1800);
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = messageInput.value.trim();
  if (!text && !selectedChatImages.length) return;
  messageInput.value = "";
  sendMessage(text);
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

resetButton.addEventListener("click", resetConversation);
chatImageButton.addEventListener("click", () => chatImageInput.click());
chatImageInput.addEventListener("change", () => {
  selectedChatImages = Array.from(chatImageInput.files || []).slice(0, 4);
  renderSelectedChatImages();
});
ragToggle.addEventListener("change", loadStatus);
advisoryMode.addEventListener("change", () => updateSessionSettings({low_confidence_mode: "advisory"}));
strictMode.addEventListener("change", () => updateSessionSettings({low_confidence_mode: "strict"}));
rerankToggle.addEventListener("change", () => updateSessionSettings({rerank_enabled: rerankToggle.checked}));
memoryToggle.addEventListener("change", () => updateSessionSettings({memory_enabled: memoryToggle.checked}));
if (longTermMemoryToggle) {
  longTermMemoryToggle.addEventListener("change", async () => {
    await updateSessionSettings({long_term_memory_enabled: longTermMemoryToggle.checked});
    await loadMemory();
  });
}
if (addLearningItemForm) {
  addLearningItemForm.addEventListener("submit", addLearningItem);
}
if (reviewWeakButton) {
  reviewWeakButton.addEventListener("click", () => {
    if (!canChat || sendButton.disabled) return;
    sendMessage("请根据我的学习记忆，优先挑选最薄弱的知识点出两道复习题，并在我回答前先给出简要复习提示。");
  });
}
document.querySelectorAll(".prompt-chip[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    const prompt = button.getAttribute("data-prompt");
    if (!prompt) return;
    messageInput.value = prompt;
    messageInput.focus();
  });
});
messageInput.addEventListener("input", () => {
  messageInput.style.height = "auto";
  messageInput.style.height = `${Math.min(messageInput.scrollHeight, 180)}px`;
});

thresholdSlider.addEventListener("input", () => {
  if (syncingControls) return;
  const value = clampThreshold(thresholdSlider.value);
  thresholdNumber.value = formatThreshold(value);
  const mode = strictMode.checked ? "strict" : "advisory";
  updateThresholdHint(value, mode);
  commitThreshold(value);
});

thresholdNumber.addEventListener("input", () => {
  if (syncingControls) return;
  const raw = thresholdNumber.value;
  if (raw === "" || raw === "-") return;  // 用户还在输入，先别拦截
  const value = clampThreshold(raw);
  thresholdSlider.value = String(value);
  const mode = strictMode.checked ? "strict" : "advisory";
  updateThresholdHint(value, mode);
  commitThreshold(value);
});

thresholdNumber.addEventListener("blur", () => {
  // 失去焦点时把数字框规整化（避免 0.7 输到 0.700001 之类），
  // 同时强制最后落一次值，防止用户输完没按回车。
  const value = clampThreshold(thresholdNumber.value);
  thresholdNumber.value = formatThreshold(value);
  commitThreshold(value);
});
memoryPanel.addEventListener("toggle", () => loadMemory());
clearMemoryButton.addEventListener("click", clearMemory);
assistantSelect.addEventListener("change", () => openAssistant(assistantSelect.value));
document.getElementById("newAssistantButton").addEventListener("click", () => showAssistantNameForm(false));
document.getElementById("renameAssistantButton").addEventListener("click", () => showAssistantNameForm(true));
document.getElementById("cancelAssistantButton").addEventListener("click", () => { assistantNameForm.hidden = true; });
assistantNameForm.addEventListener("submit", saveAssistant);
knowledgePanel.addEventListener("toggle", loadKbFiles);
uploadFilesButton.addEventListener("click", uploadKbFiles);
incrementalBuildButton.addEventListener("click", () => startBuild(false));
fullBuildButton.addEventListener("click", () => startBuild(true));

refreshKbControls();
loadKbFiles();
loadStatus();
loadMemory();
