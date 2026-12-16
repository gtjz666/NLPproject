"use strict";

const form = document.getElementById("chatForm");
const messages = document.getElementById("messages");
const input = document.getElementById("messageInput");
const send = document.getElementById("sendButton");
const reset = document.getElementById("libraryReset");
const example = document.getElementById("libraryExample");
const empty = document.getElementById("libraryEmpty");
const statusLine = document.getElementById("libraryStatus");
const labels = {
  answered: "图书馆助手 · 查询完成",
  clarify: "图书馆助手 · 引导补充",
  error: "图书馆助手 · 未完成查询",
};

const sanitizeOptions = {
  ALLOWED_TAGS: [
    "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3",
    "h4", "hr", "li", "ol", "p", "pre", "strong",
    "table", "tbody", "td", "th", "thead", "tr", "ul",
  ],
  ALLOWED_ATTR: ["class", "href", "title"],
};

function renderAssistantBody(element, text) {
  if (
    typeof marked !== "undefined"
    && typeof marked.parse === "function"
    && typeof DOMPurify !== "undefined"
    && typeof DOMPurify.sanitize === "function"
  ) {
    const html = marked.parse(String(text || ""));
    element.innerHTML = DOMPurify.sanitize(html, sanitizeOptions);
    element.querySelectorAll("a[href]").forEach((link) => {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    });
    return;
  }
  element.textContent = text || "";
}

function parseArgumentsForDisplay(raw) {
  if (typeof raw !== "string") return raw;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function addMessage(isUser, text, status = "answered", trace = []) {
  empty.hidden = true;
  const article = document.createElement("article");
  article.className = isUser ? "message user" : "message assistant";

  const metadata = document.createElement("div");
  metadata.className = isUser ? "message-meta" : `message-meta library-${status}`;
  metadata.textContent = isUser ? "你" : (labels[status] || "图书馆助手");

  const body = document.createElement("div");
  body.className = "message-body";
  if (isUser) {
    body.textContent = text || "";
  } else {
    renderAssistantBody(body, text);
  }

  article.append(metadata, body);

  if (Array.isArray(trace) && trace.length) {
    const details = document.createElement("details");
    details.className = "library-trace";
    const summary = document.createElement("summary");
    summary.textContent = `工具调用记录（${trace.length} 次 · 点击展开参数与返回结果）`;
    details.append(summary);

    for (const call of trace) {
      const card = document.createElement("div");
      card.className = "trace-card";

      const head = document.createElement("div");
      head.className = "trace-card-head";
      const toolName = document.createElement("span");
      toolName.textContent = `Tool: ${call.tool}`;
      const pill = document.createElement("span");
      pill.className = call.result && call.result.ok ? "badge ok" : "badge danger";
      pill.textContent = call.result && call.result.ok ? "调用成功" : "调用失败";
      head.append(toolName, pill);

      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(
        {
          原始参数: parseArgumentsForDisplay(call.arguments),
          归一化参数: call.normalized_arguments,
          返回结果: call.result,
        },
        null,
        2,
      );

      card.append(head, pre);
      details.append(card);
    }
    article.append(details);
  }

  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
}

function setBusy(busy, label = "") {
  send.disabled = busy;
  reset.disabled = busy;
  statusLine.textContent = label;
}

async function submitQuestion(question) {
  const cleaned = (question || "").trim();
  if (!cleaned || send.disabled) return;
  input.value = "";
  autoResizeInput();
  addMessage(true, cleaned);
  setBusy(true, "正在理解意图并调用模拟座位工具…");
  try {
    const response = await fetch("/api/library/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: cleaned }),
    });
    if (!response.ok) {
      let detail = "请求失败，请检查输入后重试。";
      try {
        const err = await response.json();
        if (typeof err.detail === "string") detail = err.detail;
      } catch {
        // keep default message
      }
      throw new Error(detail);
    }
    const payload = await response.json();
    addMessage(false, payload.answer, payload.status, payload.trace);
  } catch (error) {
    addMessage(false, error.message || "暂时无法连接图书馆助手，请稍后重试。", "error");
  } finally {
    setBusy(false);
    input.focus();
  }
}

function autoResizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion(input.value);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("input", autoResizeInput);

example.addEventListener("click", () => {
  submitQuestion(example.textContent.trim());
});

document.querySelectorAll(".library-preset").forEach((button) => {
  button.addEventListener("click", () => {
    const prompt = button.getAttribute("data-prompt");
    if (prompt) {
      input.value = prompt;
      autoResizeInput();
      input.focus();
    }
  });
});

reset.addEventListener("click", async () => {
  setBusy(true, "正在重置对话…");
  try {
    const response = await fetch("/api/library/reset", { method: "POST" });
    if (!response.ok) throw new Error("request failed");
    messages.replaceChildren(empty);
    empty.hidden = false;
    input.value = "";
    autoResizeInput();
    setBusy(false, "对话与已确认条件已重置");
  } catch {
    setBusy(false, "重置失败，请重试");
  }
  input.focus();
});
